# Development product catalog

The development catalog uses separate `portal_catalog_dev_*` tables. Existing product tables, refresh jobs, WhatsApp connections, and production reads remain unchanged.

Set `CATALOG_DEV_CUSTOMERS=<customer UUID>` in the voice runtime and portal. Set `CATALOG_DEV_WEBHOOK_SECRET` in the voice runtime. The customer allowlist makes the portal show this workspace's development catalog and makes its website import button perform a one-time WooCommerce bootstrap. The WhatsApp agent switches to the development catalog only when `CATALOG_DEV_READS=1` is set in the voice runtime.

The public receiver is `https://whatsapp.serendibai.lk/catalog-dev/webhook/<customer UUID>`. In WooCommerce, create active webhooks for `product.created`, `product.updated`, and `product.deleted`, using that URL and the same secret. WooCommerce signs each raw request body with HMAC-SHA256; the receiver verifies it, applies the product or variation change, and acknowledges the delivery. Image downloads and embeddings run after the catalog update. No recurring catalog polling is used.

Apply `portal/db/catalog-dev.sql` before importing. Use the Portal's website import action once to populate the snapshot and images; later edits arrive from WooCommerce webhooks. During the trial, leave `CATALOG_DEV_READS` unset until the initial catalog and webhook delivery are confirmed. Set it to `1` to switch only allowlisted agent reads to the development tables. Remove it to switch the agent back. The Portal's development catalog view is read-only; importing from the website refreshes the dev snapshot.

Webhook changes update product fields and variant stock in place. A product-level update preserves its stored variant rows until WooCommerce sends the corresponding variant updates. Deleted products and variants are removed from the development catalog.
