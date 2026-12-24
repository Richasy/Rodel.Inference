# Static Nginx deployment (`rin.richasy.net`)

Production origin: <https://rin.richasy.net/>. The site exports pure static files (`out/`) served
directly by Nginx with no Node.js runtime or database on the host.

## Server layout

- `/home/www/rin/releases/<release-id>/` — immutable release directories containing exported files and `.gz` companions.
- `/home/www/rin/current` — symlink pointing to the active release (Nginx `root`).
- `/etc/nginx/sites-available/rin.conf` — copy of [`nginx.conf`](nginx.conf), linked from `sites-enabled/`.
- `/etc/letsencrypt/live/rin.richasy.net/` — TLS certificate managed by Certbot (private keys remain on the server).

## Packaging a release

From `website/`:

```powershell
npm ci
npm audit --audit-level=low
npm run lint
npm run types:check
npm run build
npm run check:static
npm run package:static
```

`package:static` copies browser-served files from `out/` into a fresh `build/publish-*` directory,
strips `.map` files, rejects source-map references, symlinks, and unexpected extensions, generates
`.gz` companions for text assets, and writes a sibling SHA-256 manifest outside the public directory.

## Atomic cutover & rollback

1. Upload only the `build/publish-*` directory contents into `/home/www/rin/releases/<release-id>/`.
2. Verify file permissions (`755` directories, `644` files) and check the SHA-256 manifest.
3. Atomically switch the `current` symlink on the same filesystem (`ln -sfn` to a temporary symlink
   followed by `mv -T`), keeping previous releases intact for instant rollback.
4. Before modifying Nginx configuration, run `sudo nginx -t` and reload with `sudo systemctl reload nginx`.

## Caching & security headers

- `/_next/static/` assets are content-hashed and cached for 1 year (`immutable`).
- HTML pages, `search-index.json`, `sitemap.xml`, and `llms.txt` use `no-cache` so updates propagate immediately.
- Missing paths return HTTP 404 via `/404.html`; dotfiles and `.map` paths are explicitly rejected with 404.
- `gzip_static on` serves pre-compressed `.gz` assets without per-request CPU overhead.
