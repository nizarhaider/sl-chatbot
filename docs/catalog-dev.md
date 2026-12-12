# Development catalog lane

The development catalog is an additive WooCommerce snapshot stored in `portal_catalog_dev_products`, `portal_catalog_dev_images` and `portal_catalog_dev_sync`. It does not update `portal_products` or change the existing refresh job. The scheduled sync defaults to disabled and only processes customer IDs in `CATALOG_DEV_CUSTOMERS`.

Apply `portal/db/catalog-dev.sql` once before enabling the job. Set `CATALOG_DEV_SYNC=1`, `CATALOG_DEV_CUSTOMERS=<customer UUID>` and optionally `CATALOG_DEV_SYNC_SECONDS=60`. The job fetches WooCommerce products and variants, stores current price and stock, downloads new product images, and computes image embeddings in the background. Check `portal_catalog_dev_sync` for the last successful refresh and duration.

Only after the snapshot is ready, set `CATALOG_DEV_READS=1` to make the WhatsApp agent read from the development tables for those customer IDs. Product lookups then use the snapshot without calling WooCommerce. Keep `CATALOG_DEV_METRICS=1` on during the trial to log catalog, stock, image matching, model and total reply milliseconds. Unset `CATALOG_DEV_READS` to return the agent to `portal_products`; unset `CATALOG_DEV_SYNC` to pause the development job.

This first connector is WooCommerce and polls the full product and variant listing every 60 seconds. Shopify, authenticated connectors and webhook-driven updates are not part of this trial. The new lane must not be enabled until the additive SQL has been applied and a successful sync is visible.
