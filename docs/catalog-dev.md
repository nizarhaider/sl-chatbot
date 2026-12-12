# Development catalog sync

The development catalog lives in the additive `portal_catalog_dev_*` tables. Production tables, refresh jobs, and agent behavior are unchanged.

Set `CATALOG_DEV_CUSTOMERS=<customer UUID>` in the portal and voice runtime to expose the read/write development catalog for that workspace. The Portal's website import button performs a full initial import into the development tables. Set `CATALOG_DEV_SYNC=1` in the voice runtime to start its five-minute sync job; `CATALOG_DEV_SYNC_SECONDS` can override the interval.

After the initial import, the WooCommerce connector queries the public Store API for products and variants modified since the last successful check. It also reads compact product and variant snapshots (IDs, stock status, and any low-stock remainder) to catch additions, removals, local deletions, and stock changes. It fetches full product data only for new, changed, or locally edited rows. Image bytes and embeddings are fetched only for new or changed image URLs; stock and text changes do not trigger image work. Website values overwrite local edits on the next successful check.

Stock availability is synchronized per product and variant. The public Store API may expose a low-stock remainder, but it does not provide an exact quantity for every product; this lane can only mirror the stock data the public endpoint returns.

Each successful sync records its timestamp and product count in `portal_catalog_dev_sync`. Agent reads remain on the current catalog; do not set `CATALOG_DEV_READS` as part of this catalog-only trial. The development connector currently supports WooCommerce. Other e-commerce platforms can be added behind the same normalized catalog shape when needed.
