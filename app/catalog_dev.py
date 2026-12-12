import asyncio
import hashlib
import html
import json
import logging
import os
import re
import time
from datetime import UTC, timedelta
from io import BytesIO
from urllib.parse import urlencode, urljoin, urlsplit

import aiohttp
import psycopg
from google import genai
from PIL import Image, ImageOps
from psycopg.types.json import Jsonb

from app.tools import connection, image_embedding, public_get

logger = logging.getLogger(__name__)


def image_key(value):
    return re.sub(r"-\d+x\d+(?=\.[^./]+$)", "", value)


def content_hash(row):
    fields = ("website_id", "product_url", "name", "sku", "description", "category", "unit", "price", "regular_price", "currency", "stock", "status", "website_in_stock", "website_variant_stock", "website_image_url", "website_images")
    value = {key: row.get(key) for key in fields}
    for key in ("price", "regular_price"):
        if value[key] is not None:
            value[key] = float(value[key])
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_product(product, variations):
    prices = product.get("prices") or {}
    precision = int(prices.get("currency_minor_unit", 2))
    urls = []
    for image in product.get("images") or []:
        if not isinstance(image, dict) or not image.get("src"):
            continue
        sized = [(url, int(width)) for url, width in re.findall(r"(\S+)\s+(\d+)w", image.get("srcset", "")) if 384 <= int(width) <= 768]
        url = min(sized, key=lambda item: abs(item[1] - 600))[0] if sized else str(image.get("thumbnail") or image["src"])
        if url.startswith(("http://", "https://")) and url not in urls:
            urls.append(url)
    variants = []
    for option in product.get("variations") or []:
        detail = variations.get(str(option.get("id"))) if isinstance(option, dict) else None
        if not detail:
            raise ValueError("Incomplete WooCommerce product variants")
        variant_prices = detail.get("prices") or {}
        variant_precision = int(variant_prices.get("currency_minor_unit", precision))
        variants.append({"id": str(option["id"]), "options": option.get("attributes"), "in_stock": detail["is_in_stock"], "stock_quantity": detail.get("low_stock_remaining") if isinstance(detail.get("low_stock_remaining"), int) else None, "price": int(variant_prices["price"]) / 10**variant_precision if variant_prices.get("price") not in (None, "") else None, "regular_price": int(variant_prices["regular_price"]) / 10**variant_precision if variant_prices.get("regular_price") not in (None, "") else None})
    row = {"website_id": str(product["id"]), "product_url": str(product.get("permalink") or ""), "name": html.unescape(str(product["name"]))[:200], "sku": str(product.get("sku") or "")[:100], "description": html.unescape(re.sub(r"<[^>]*>", " ", str(product.get("description") or "")))[:5000], "category": html.unescape(str((product.get("categories") or [{}])[0].get("name") or "Product"))[:100], "unit": "unit", "price": int(prices["price"]) / 10**precision if prices.get("price") not in (None, "") else None, "regular_price": int(prices["regular_price"]) / 10**precision if prices.get("regular_price") not in (None, "") else None, "currency": str(prices.get("currency_code") or "")[:10], "stock": product.get("low_stock_remaining") if isinstance(product.get("low_stock_remaining"), int) else None, "status": "active", "website_in_stock": product.get("is_in_stock"), "website_variant_stock": variants or None, "website_image_url": urls[0] if urls else "", "website_images": urls}
    row["content_hash"] = content_hash(row)
    return row


async def read_products(endpoint, domain, params, limit):
    products = []
    for page in range(1, limit + 1):
        body, kind, final = await public_get(endpoint + "?" + urlencode({**params, "per_page": 100, "page": page}))
        if (urlsplit(final).hostname or "").lower().removeprefix("www.") != domain or "json" not in kind.lower():
            raise ValueError("Invalid WooCommerce response")
        batch = json.loads(body)
        if not isinstance(batch, list) or any(not isinstance(item, dict) or not item.get("id") for item in batch):
            raise ValueError("Incomplete WooCommerce catalogue")
        products.extend(batch)
        if len(batch) < 100:
            return products
    raise ValueError("WooCommerce catalogue exceeds configured limit")


async def prepare_images(customer_id, rows):
    image_urls = list(dict.fromkeys(url for row in rows for url in row["website_images"]))
    if not image_urls:
        return {}
    with connection() as db:
        current = {(row["website_id"], image_key(row["url"])): row for row in db.execute("select p.website_id,i.url,i.image,i.embedding from portal_catalog_dev_images i join portal_catalog_dev_products p on p.id=i.product_id where p.customer_id=%s", (customer_id,)).fetchall()}
        source = {(row["website_id"], image_key(row["url"])): row for row in db.execute("select p.website_id,i.url,i.image,i.embedding from portal_product_images i join portal_products p on p.id=i.product_id where p.customer_id=%s", (customer_id,)).fetchall()}
    client_images = {}
    missing = []
    by_url = {url: row["website_id"] for row in rows for url in row["website_images"]}
    for url in image_urls:
        key = (by_url[url], image_key(url))
        cached = current.get(key)
        if cached and cached["embedding"]:
            if cached["url"] != url:
                client_images[url] = (bytes(cached["image"]), cached["embedding"])
            continue
        cached = source.get(key)
        if cached and cached["embedding"]:
            client_images[url] = (bytes(cached["image"]), cached["embedding"])
        else:
            missing.append(url)
    semaphore = asyncio.Semaphore(8)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"]) if missing else None

    async def prepare_image(url):
        try:
            async with semaphore:
                data, kind, _ = await public_get(url, 5_000_000)
                if not kind.startswith("image/"):
                    return url, None, None
                with Image.open(BytesIO(data)) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((768, 768))
                    output = BytesIO()
                    image.save(output, format="JPEG", quality=85)
                image_data = output.getvalue()
                return url, image_data, await image_embedding(client, image_data)
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError, IndexError, RuntimeError, genai.errors.APIError):
            logger.warning("Dev catalogue image prep failed", exc_info=True)
            return url, None, None

    if missing:
        try:
            prepared = await asyncio.gather(*(prepare_image(url) for url in missing))
            client_images.update({url: (data, embedding) for url, data, embedding in prepared if data and embedding})
        finally:
            await client.aio.aclose()
    return client_images


async def sync_woocommerce(customer_id, website, full=True):
    if not full:
        def sync_state():
            with connection() as db:
                return db.execute("select source,last_success_at from portal_catalog_dev_sync where customer_id=%s", (customer_id,)).fetchone()
        state = await asyncio.to_thread(sync_state)
        if state and state["source"] == "WooCommerce incremental v2" and state["last_success_at"]:
            return await sync_woocommerce_incremental(customer_id, website, state["last_success_at"])
    started = time.perf_counter()
    await asyncio.to_thread(record_sync_state, customer_id, "syncing", "")
    domain = (urlsplit(website).hostname or "").lower().removeprefix("www.")
    if not domain:
        raise ValueError("Invalid website")
    endpoint = urljoin(website, "/wp-json/wc/store/v1/products")

    async def read(url):
        body, kind, final = await public_get(url)
        if (urlsplit(final).hostname or "").lower().removeprefix("www.") != domain or "json" not in kind.lower():
            raise ValueError("Invalid WooCommerce response")
        return json.loads(body)

    products = []
    for page in range(1, 22):
        batch = await read(endpoint + "?" + urlencode({"per_page": 100, "page": page}))
        if not isinstance(batch, list) or any(not isinstance(item, dict) or not item.get("id") or not item.get("name") for item in batch):
            raise ValueError("Incomplete WooCommerce catalogue")
        products.extend(batch)
        if len(batch) < 100:
            break
    else:
        raise ValueError("WooCommerce catalogue exceeds 2,000 products")
    variations = {}
    for page in range(1, 102) if products else []:
        batch = await read(endpoint + "?" + urlencode({"type": "variation", "per_page": 100, "page": page}))
        if not isinstance(batch, list):
            raise TypeError("Incomplete WooCommerce variants")
        for variant in batch:
            if not isinstance(variant, dict) or not variant.get("id") or not isinstance(variant.get("is_in_stock"), bool):
                raise ValueError("Invalid WooCommerce variant")
            variations[str(variant["id"])] = variant
        if len(batch) < 100:
            break
    else:
        raise ValueError("WooCommerce variants exceed 10,000 items")

    normalized = [normalize_product(product, variations) for product in products]
    changed = normalized
    client_images = await prepare_images(customer_id, changed)

    ids = [row["website_id"] for row in normalized]
    def save():
        with connection() as db:
            db.execute("select id from customers where id=%s for update", (customer_id,))
            for row in changed:
                db.execute("""insert into portal_catalog_dev_products(customer_id,website_id,product_url,name,sku,description,category,unit,price,regular_price,currency,stock,status,website_in_stock,website_variant_stock,website_stock_checked_at,website_image_url,website_images,content_hash)
                    values(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,now(),%s,%s::jsonb,%s)
                    on conflict(customer_id,website_id) do update set product_url=excluded.product_url,name=excluded.name,sku=excluded.sku,description=excluded.description,category=excluded.category,unit=excluded.unit,price=excluded.price,regular_price=excluded.regular_price,currency=excluded.currency,stock=excluded.stock,status=excluded.status,website_in_stock=excluded.website_in_stock,website_variant_stock=excluded.website_variant_stock,website_stock_checked_at=now(),website_image_url=excluded.website_image_url,website_images=excluded.website_images,content_hash=excluded.content_hash,updated_at=case when portal_catalog_dev_products.content_hash is distinct from excluded.content_hash then now() else portal_catalog_dev_products.updated_at end""",
                    (customer_id,row["website_id"],row["product_url"],row["name"],row["sku"],row["description"],row["category"],row["unit"],row["price"],row["regular_price"],row["currency"],row["stock"],row["status"],row["website_in_stock"],json.dumps(row["website_variant_stock"]),row["website_image_url"],json.dumps(row["website_images"]),row["content_hash"]))
                product_id = db.execute("select id from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id,row["website_id"])).fetchone()["id"]
                db.execute("delete from portal_catalog_dev_images where product_id=%s and not(url=any(%s))", (product_id,row["website_images"]))
                for url in row["website_images"]:
                    image_data, embedding = client_images.get(url, (None, None))
                    if image_data and embedding:
                        db.execute("insert into portal_catalog_dev_images(product_id,url,image,image_type,embedding) values(%s,%s,%s,'image/jpeg',%s) on conflict(product_id,url) do update set image=excluded.image,image_type=excluded.image_type,embedding=excluded.embedding where portal_catalog_dev_images.embedding is null", (product_id,url,image_data,Jsonb(embedding)))
            db.execute("delete from portal_catalog_dev_products where customer_id=%s and website_id is not null and not(website_id=any(%s))", (customer_id,ids))
            duration = int((time.perf_counter()-started)*1000)
            db.execute("""insert into portal_catalog_dev_sync(customer_id,source,status,product_count,last_started_at,last_success_at,duration_ms,error) values(%s,'WooCommerce incremental v2','ready',%s,now(),now(),%s,'') on conflict(customer_id) do update set source=excluded.source,status=excluded.status,product_count=excluded.product_count,last_success_at=now(),duration_ms=excluded.duration_ms,error=''""", (customer_id,len(normalized),duration))
            return {"count":len(normalized),"changed":len(changed),"duration_ms":duration}
    result = await asyncio.to_thread(save)
    logger.info("dev catalogue sync complete customer=%s products=%d changed=%d duration_ms=%d", customer_id, result["count"], result["changed"], result["duration_ms"])
    return result


async def sync_woocommerce_incremental(customer_id, website, cursor):
    started = time.perf_counter()
    await asyncio.to_thread(record_sync_state, customer_id, "syncing", "")
    domain = (urlsplit(website).hostname or "").lower().removeprefix("www.")
    if not domain:
        raise ValueError("Invalid website")
    endpoint = urljoin(website, "/wp-json/wc/store/v1/products")
    after = (cursor.astimezone(UTC) - timedelta(seconds=60)).isoformat()
    params = {"after": after, "date_column": "modified_gmt"}
    changed_products = await read_products(endpoint, domain, params, 21)
    changed_variations = await read_products(endpoint, domain, {**params, "type": "variation"}, 101)

    def load_current():
        with connection() as db:
            return [dict(row) for row in db.execute("select website_id,product_url,name,sku,description,category,unit,price,regular_price,currency,stock,status,website_in_stock,website_variant_stock,website_image_url,website_images,content_hash from portal_catalog_dev_products where customer_id=%s and website_id is not null", (customer_id,)).fetchall()]
    current = await asyncio.to_thread(load_current)
    current_by_id = {row["website_id"]: row for row in current}

    product_ids = list(current_by_id)
    website_products = await read_products(endpoint, domain, {"_fields": "id,is_in_stock,low_stock_remaining"}, 21)
    website_product_map = {str(row["id"]): row for row in website_products}
    website_product_ids = set(website_product_map)
    deleted_products = set(product_ids) - website_product_ids
    new_products = website_product_ids - set(product_ids)
    variant_parent = {str(variant["id"]): row["website_id"] for row in current for variant in (row["website_variant_stock"] or []) if variant.get("id")}
    website_variations = await read_products(endpoint, domain, {"type": "variation", "_fields": "id,parent,is_in_stock,low_stock_remaining"}, 101)
    website_variant_map = {str(row["id"]): row for row in website_variations}
    website_variant_parent = {key: str(row.get("parent") or "") for key, row in website_variant_map.items()}
    deleted_variants = set(variant_parent) - set(website_variant_parent)
    new_variants = set(website_variant_parent) - set(variant_parent)

    parents = {str(row["id"]): row for row in changed_products if row.get("type") != "variation"}
    parents_to_refresh = set(parents)
    parents_to_refresh.update(str(row["parent"]) for row in changed_variations if row.get("parent"))
    parents_to_refresh.update(variant_parent[variant_id] for variant_id in deleted_variants)
    parents_to_refresh.update(website_variant_parent[variant_id] for variant_id in new_variants if website_variant_parent[variant_id])
    parents_to_refresh.update(new_products)
    for product_id, row in current_by_id.items():
        remote = website_product_map.get(product_id)
        if remote and (row["website_in_stock"] != remote.get("is_in_stock") or row["stock"] != remote.get("low_stock_remaining")):
            parents_to_refresh.add(product_id)
    for variant_id, product_id in variant_parent.items():
        remote = website_variant_map.get(variant_id)
        current_variant = next((item for item in current_by_id[product_id]["website_variant_stock"] or [] if str(item.get("id")) == variant_id), {})
        if remote and (current_variant.get("in_stock") != remote.get("is_in_stock") or current_variant.get("stock_quantity") != remote.get("low_stock_remaining")):
            parents_to_refresh.add(product_id)
    parents_to_refresh.update(row["website_id"] for row in current if content_hash(row) != row["content_hash"])

    fetch_ids = sorted(parents_to_refresh - set(parents) - deleted_products)
    for start in range(0, len(fetch_ids), 100):
        query = {"include": ",".join(fetch_ids[start:start + 100])}
        for product in await read_products(endpoint, domain, query, 1):
            parents[str(product["id"])] = product

    refreshed_ids = sorted(set(parents) - deleted_products)
    variant_details = {}
    for start in range(0, len(refreshed_ids), 100):
        query = {"type": "variation", "parent": ",".join(refreshed_ids[start:start + 100])}
        for variant in await read_products(endpoint, domain, query, 101):
            variant_details.setdefault(str(variant.get("parent") or ""), {})[str(variant["id"])] = variant

    normalized = [normalize_product(row, variant_details.get(str(row["id"]), {})) for row in parents.values() if str(row["id"]) not in deleted_products]
    changed = [row for row in normalized if row["website_id"] not in current_by_id or row["content_hash"] != current_by_id[row["website_id"]]["content_hash"] or content_hash(current_by_id[row["website_id"]]) != current_by_id[row["website_id"]]["content_hash"]]
    client_images = await prepare_images(customer_id, changed)

    def save():
        with connection() as db:
            db.execute("select id from customers where id=%s for update", (customer_id,))
            for row in changed:
                db.execute("""insert into portal_catalog_dev_products(customer_id,website_id,product_url,name,sku,description,category,unit,price,regular_price,currency,stock,status,website_in_stock,website_variant_stock,website_stock_checked_at,website_image_url,website_images,content_hash)
                    values(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,now(),%s,%s::jsonb,%s)
                    on conflict(customer_id,website_id) do update set product_url=excluded.product_url,name=excluded.name,sku=excluded.sku,description=excluded.description,category=excluded.category,unit=excluded.unit,price=excluded.price,regular_price=excluded.regular_price,currency=excluded.currency,stock=excluded.stock,status=excluded.status,website_in_stock=excluded.website_in_stock,website_variant_stock=excluded.website_variant_stock,website_stock_checked_at=now(),website_image_url=excluded.website_image_url,website_images=excluded.website_images,content_hash=excluded.content_hash,updated_at=now()""",
                    (customer_id,row["website_id"],row["product_url"],row["name"],row["sku"],row["description"],row["category"],row["unit"],row["price"],row["regular_price"],row["currency"],row["stock"],row["status"],row["website_in_stock"],json.dumps(row["website_variant_stock"]),row["website_image_url"],json.dumps(row["website_images"]),row["content_hash"]))
                product_id = db.execute("select id from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id,row["website_id"])).fetchone()["id"]
                db.execute("delete from portal_catalog_dev_images where product_id=%s and not(url=any(%s))", (product_id,row["website_images"]))
                for url in row["website_images"]:
                    image_data, embedding = client_images.get(url, (None, None))
                    if image_data and embedding:
                        db.execute("insert into portal_catalog_dev_images(product_id,url,image,image_type,embedding) values(%s,%s,%s,'image/jpeg',%s) on conflict(product_id,url) do update set image=excluded.image,image_type=excluded.image_type,embedding=excluded.embedding where portal_catalog_dev_images.embedding is null", (product_id,url,image_data,Jsonb(embedding)))
            db.execute("delete from portal_catalog_dev_products where customer_id=%s and website_id=any(%s)", (customer_id,list(deleted_products)))
            count = db.execute("select count(*) as count from portal_catalog_dev_products where customer_id=%s and website_id is not null", (customer_id,)).fetchone()["count"]
            duration = int((time.perf_counter()-started)*1000)
            db.execute("""insert into portal_catalog_dev_sync(customer_id,source,status,product_count,last_started_at,last_success_at,duration_ms,error) values(%s,'WooCommerce incremental v2','ready',%s,now(),now(),%s,'') on conflict(customer_id) do update set source=excluded.source,status=excluded.status,product_count=excluded.product_count,last_success_at=now(),duration_ms=excluded.duration_ms,error=''""", (customer_id,count,duration))
            return {"count":count,"changed":len(changed),"deleted":len(deleted_products),"duration_ms":duration}
    result = await asyncio.to_thread(save)
    logger.info("dev catalogue delta customer=%s products=%d changed=%d deleted=%d duration_ms=%d", customer_id, result["count"], result["changed"], result["deleted"], result["duration_ms"])
    return result


async def refresh_dev_catalogue():
    try:
        interval = max(30, int(os.environ.get("CATALOG_DEV_SYNC_SECONDS", "300")))
    except ValueError:
        interval = 300
    customer_ids = [value.strip() for value in os.environ.get("CATALOG_DEV_CUSTOMERS", "").split(",") if value.strip()]
    while True:
        cycle_started = time.perf_counter()
        try:
            def websites():
                with connection() as db:
                    if not customer_ids:
                        return []
                    return db.execute("select id::text,website_url from customers where id=any(%s::uuid[]) and website_url<>'' order by id", (customer_ids,)).fetchall()
            for row in await asyncio.to_thread(websites):
                try:
                    await sync_woocommerce(row["id"], row["website_url"], full=False)
                except (ValueError, TypeError, KeyError, IndexError, aiohttp.ClientError, TimeoutError, OSError, RuntimeError, psycopg.Error, genai.errors.APIError) as error:
                    logger.warning("dev catalogue sync failed customer=%s error=%s", row["id"], type(error).__name__)
                    await asyncio.to_thread(record_sync_state, row["id"], "error", type(error).__name__)
        except (ValueError, TypeError, aiohttp.ClientError, TimeoutError, OSError, psycopg.Error) as error:
            logger.warning("dev catalogue scheduler failed error=%s", type(error).__name__)
        await asyncio.sleep(max(1, interval - (time.perf_counter() - cycle_started)))


def record_sync_state(customer_id, status, error):
    with connection() as db:
        db.execute("""insert into portal_catalog_dev_sync(customer_id,source,status,last_started_at,error)
            values(%s,'WooCommerce',%s,now(),%s) on conflict(customer_id) do update set status=excluded.status,last_started_at=now(),error=excluded.error""", (customer_id, status, error))
