import asyncio
import decimal
import hashlib
import html
import json
import logging
import os
import re
import time
from io import BytesIO
from urllib.parse import urlencode, urljoin, urlsplit

import aiohttp
from google import genai
from PIL import Image, ImageOps
from psycopg.types.json import Jsonb

from app.tools import connection, image_embedding, public_get

logger = logging.getLogger(__name__)


def image_key(value):
    return re.sub(r"-\d+x\d+(?=\.[^./]+$)", "", value)


def apply_woocommerce_webhook(customer_id, topic, payload):
    if topic not in {"product.created", "product.updated", "product.deleted"}:
        raise ValueError("Unsupported WooCommerce webhook topic")
    if not isinstance(payload, dict) or not payload.get("id"):
        raise ValueError("Invalid WooCommerce product payload")
    product_id = str(payload["id"])
    with connection() as db:
        if topic == "product.deleted":
            parent_id = str(payload.get("parent_id") or "")
            if parent_id:
                row = db.execute("select id,website_variant_stock from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id, parent_id)).fetchone()
                if row:
                    variants = [item for item in (row["website_variant_stock"] or []) if str(item.get("id")) != product_id]
                    db.execute("update portal_catalog_dev_products set website_variant_stock=%s::jsonb,website_stock_checked_at=now(),updated_at=now() where id=%s", (json.dumps(variants), row["id"]))
            else:
                db.execute("delete from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id, product_id))
            return

        if payload.get("parent_id"):
            parent_id = str(payload["parent_id"])
            row = db.execute("select id,website_variant_stock from portal_catalog_dev_products where customer_id=%s and website_id=%s for update", (customer_id, parent_id)).fetchone()
            if not row:
                return
            variants = row["website_variant_stock"] or []
            variant = {"id": product_id, "options": payload.get("attributes") or [], "in_stock": payload.get("stock_status") == "instock", "stock_quantity": payload.get("stock_quantity"), "price": float(decimal.Decimal(payload["price"])) if payload.get("price") else None, "regular_price": float(decimal.Decimal(payload["regular_price"])) if payload.get("regular_price") else None}
            variants = [item for item in variants if str(item.get("id")) != product_id]
            variants.append(variant)
            db.execute("update portal_catalog_dev_products set website_variant_stock=%s::jsonb,website_in_stock=%s,website_stock_checked_at=now(),updated_at=now() where id=%s", (json.dumps(variants), any(item["in_stock"] for item in variants), row["id"]))
            return

        images = [image.get("src", "") for image in payload.get("images", []) if isinstance(image, dict) and str(image.get("src", "")).startswith(("http://", "https://"))]
        current = db.execute("select website_variant_stock,currency from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id, product_id)).fetchone()
        variants = current["website_variant_stock"] if current else None
        if variants:
            variant_ids = {str(item.get("id")) for item in variants}
            listed_ids = {str(value) for value in payload.get("variations", [])}
            if variant_ids and listed_ids:
                variants = [item for item in variants if str(item.get("id")) in listed_ids]
        row = {"website_id": product_id, "product_url": payload.get("permalink") or "", "name": html.unescape(str(payload.get("name") or ""))[:200], "sku": str(payload.get("sku") or "")[:100], "description": html.unescape(re.sub(r"<[^>]*>", " ", str(payload.get("description") or "")))[:5000], "category": html.unescape(str((payload.get("categories") or [{}])[0].get("name") or "Product"))[:100], "price": float(decimal.Decimal(payload["price"])) if payload.get("price") else None, "regular_price": float(decimal.Decimal(payload["regular_price"])) if payload.get("regular_price") else None, "currency": str(payload.get("currency") or (current["currency"] if current else ""))[:10], "website_in_stock": payload.get("stock_status") == "instock", "website_variant_stock": variants, "website_image_url": images[0] if images else "", "website_images": images}
        row["content_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        db.execute("""insert into portal_catalog_dev_products(customer_id,website_id,product_url,name,sku,description,category,price,regular_price,currency,website_in_stock,website_variant_stock,website_stock_checked_at,website_image_url,website_images,content_hash)
            values(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,now(),%s,%s::jsonb,%s)
            on conflict(customer_id,website_id) do update set product_url=excluded.product_url,name=excluded.name,sku=excluded.sku,description=excluded.description,category=excluded.category,price=excluded.price,regular_price=excluded.regular_price,currency=excluded.currency,website_in_stock=excluded.website_in_stock,website_variant_stock=coalesce(excluded.website_variant_stock,portal_catalog_dev_products.website_variant_stock),website_stock_checked_at=now(),website_image_url=excluded.website_image_url,website_images=excluded.website_images,content_hash=excluded.content_hash,updated_at=now()""", (customer_id, row["website_id"], row["product_url"], row["name"], row["sku"], row["description"], row["category"], row["price"], row["regular_price"], row["currency"], row["website_in_stock"], json.dumps(row["website_variant_stock"]), row["website_image_url"], json.dumps(row["website_images"]), row["content_hash"]))


async def cache_webhook_images(customer_id, product_id, urls):
    if not urls:
        return
    with connection() as db:
        row = db.execute("select id from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id, product_id)).fetchone()
        if not row:
            return
        current = {item["url"]: item for item in db.execute("select url,embedding from portal_catalog_dev_images where product_id=%s", (row["id"],)).fetchall()}
        db.execute("delete from portal_catalog_dev_images where product_id=%s and not(url=any(%s))", (row["id"], urls))
    missing = [url for url in urls if not current.get(url) or not current[url]["embedding"]]
    if not missing:
        return
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    async def prepare(url):
        try:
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
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError, RuntimeError, genai.errors.APIError):
            logger.warning("Dev catalog webhook image prep failed", exc_info=True)
            return url, None, None
    try:
        prepared = await asyncio.gather(*(prepare(url) for url in missing))
    finally:
        await client.aio.aclose()
    with connection() as db:
        for url, image, embedding in prepared:
            if image and embedding:
                db.execute("insert into portal_catalog_dev_images(product_id,url,image,image_type,embedding) values(%s,%s,%s,'image/jpeg',%s) on conflict(product_id,url) do update set image=excluded.image,image_type=excluded.image_type,embedding=excluded.embedding", (row["id"], url, image, Jsonb(embedding)))


async def sync_woocommerce(customer_id, website):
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
    if not products:
        raise ValueError("WooCommerce catalogue is empty")

    variations = {}
    for page in range(1, 102):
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

    normalized = []
    for product in products:
        prices = product.get("prices") or {}
        precision = int(prices.get("currency_minor_unit", 2))
        images = product.get("images") or []
        urls = []
        for image in images:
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
            variants.append({"id": str(option["id"]), "options": option.get("attributes"), "in_stock": detail["is_in_stock"], "stock_quantity": detail.get("quantity") if isinstance(detail.get("quantity"), int) else None, "price": int(variant_prices["price"]) / 10**variant_precision if variant_prices.get("price") not in (None, "") else None, "regular_price": int(variant_prices["regular_price"]) / 10**variant_precision if variant_prices.get("regular_price") not in (None, "") else None})
        description = html.unescape(re.sub(r"<[^>]*>", " ", str(product.get("description") or "")))[:5000]
        row = {"website_id": str(product["id"]), "product_url": str(product.get("permalink") or ""), "name": html.unescape(str(product["name"]))[:200], "sku": str(product.get("sku") or "")[:100], "description": description, "category": html.unescape(str((product.get("categories") or [{}])[0].get("name") or "Product"))[:100], "price": int(prices["price"]) / 10**precision if prices.get("price") not in (None, "") else None, "regular_price": int(prices["regular_price"]) / 10**precision if prices.get("regular_price") not in (None, "") else None, "currency": str(prices.get("currency_code") or "")[:10], "website_in_stock": product.get("is_in_stock"), "website_variant_stock": variants or None, "website_image_url": urls[0] if urls else "", "website_images": urls}
        row["content_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        normalized.append(row)

    image_urls = list(dict.fromkeys(url for row in normalized for url in row["website_images"]))
    with connection() as db:
        current = {(row["website_id"], image_key(row["url"])): row for row in db.execute("select p.website_id,i.url,i.image,i.embedding from portal_catalog_dev_images i join portal_catalog_dev_products p on p.id=i.product_id where p.customer_id=%s", (customer_id,)).fetchall()}
        source = {(row["website_id"], image_key(row["url"])): row for row in db.execute("select p.website_id,i.url,i.image,i.embedding from portal_product_images i join portal_products p on p.id=i.product_id where p.customer_id=%s", (customer_id,)).fetchall()}
    client_images = {}
    missing = []
    for url in image_urls:
        product_id = next(row["website_id"] for row in normalized if url in row["website_images"])
        key = (product_id, image_key(url))
        saved_current = current.get(key)
        if saved_current and saved_current["embedding"]:
            if saved_current["url"] != url:
                client_images[url] = (bytes(saved_current["image"]), saved_current["embedding"])
            continue
        saved = source.get(key)
        if saved and saved["embedding"]:
            client_images[url] = (bytes(saved["image"]), saved["embedding"])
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
        prepared = await asyncio.gather(*(prepare_image(url) for url in missing))
        client_images = {url: (data, embedding) for url, data, embedding in prepared}
    if client:
        await client.aio.aclose()

    ids = [row["website_id"] for row in normalized]
    def save():
        with connection() as db:
            db.execute("select id from customers where id=%s for update", (customer_id,))
            for row in normalized:
                db.execute("""insert into portal_catalog_dev_products(customer_id,website_id,product_url,name,sku,description,category,price,regular_price,currency,website_in_stock,website_variant_stock,website_stock_checked_at,website_image_url,website_images,content_hash)
                    values(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,now(),%s,%s::jsonb,%s)
                    on conflict(customer_id,website_id) do update set product_url=excluded.product_url,name=excluded.name,sku=excluded.sku,description=excluded.description,category=excluded.category,price=excluded.price,regular_price=excluded.regular_price,currency=excluded.currency,website_in_stock=excluded.website_in_stock,website_variant_stock=excluded.website_variant_stock,website_stock_checked_at=now(),website_image_url=excluded.website_image_url,website_images=excluded.website_images,content_hash=excluded.content_hash,updated_at=case when portal_catalog_dev_products.content_hash is distinct from excluded.content_hash then now() else portal_catalog_dev_products.updated_at end""",
                    (customer_id,row["website_id"],row["product_url"],row["name"],row["sku"],row["description"],row["category"],row["price"],row["regular_price"],row["currency"],row["website_in_stock"],json.dumps(row["website_variant_stock"]),row["website_image_url"],json.dumps(row["website_images"]),row["content_hash"]))
                product_id = db.execute("select id from portal_catalog_dev_products where customer_id=%s and website_id=%s", (customer_id,row["website_id"])).fetchone()["id"]
                db.execute("delete from portal_catalog_dev_images where product_id=%s and not(url=any(%s))", (product_id,row["website_images"]))
                for url in row["website_images"]:
                    image_data, embedding = client_images.get(url, (None, None))
                    if image_data and embedding:
                        db.execute("insert into portal_catalog_dev_images(product_id,url,image,image_type,embedding) values(%s,%s,%s,'image/jpeg',%s) on conflict(product_id,url) do update set image=excluded.image,image_type=excluded.image_type,embedding=excluded.embedding where portal_catalog_dev_images.embedding is null", (product_id,url,image_data,Jsonb(embedding)))
            db.execute("delete from portal_catalog_dev_products where customer_id=%s and website_id is not null and not(website_id=any(%s))", (customer_id,ids))
            duration = int((time.perf_counter()-started)*1000)
            db.execute("""insert into portal_catalog_dev_sync(customer_id,source,status,product_count,last_started_at,last_success_at,duration_ms,error) values(%s,'WooCommerce','ready',%s,now(),now(),%s,'') on conflict(customer_id) do update set source=excluded.source,status=excluded.status,product_count=excluded.product_count,last_success_at=now(),duration_ms=excluded.duration_ms,error=''""", (customer_id,len(normalized),duration))
            return {"count":len(normalized),"duration_ms":duration}
    result = await asyncio.to_thread(save)
    logger.info("dev catalogue sync complete customer=%s products=%d duration_ms=%d", customer_id, result["count"], result["duration_ms"])
    return result


def record_sync_state(customer_id, status, error):
    with connection() as db:
        db.execute("""insert into portal_catalog_dev_sync(customer_id,source,status,last_started_at,error)
            values(%s,'WooCommerce',%s,now(),%s) on conflict(customer_id) do update set status=excluded.status,last_started_at=now(),error=excluded.error""", (customer_id, status, error))
