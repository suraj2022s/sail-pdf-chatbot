# TLS certificates

Place SAIL's internal CA-issued certificate and private key here as:

- `cert.pem` — the certificate (full chain, if an intermediate CA is involved)
- `key.pem` — the private key

Used by the Caddy reverse proxy defined in `docker-compose.tls.yml` / `../Caddyfile`.

Do **not** use a public Let's Encrypt certificate for an internal-only deployment —
request one from SAIL's internal CA instead. These files are gitignored; never commit
real certificate/key material to source control.
