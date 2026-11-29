# Bundled fonts

Archivo, Plus Jakarta Sans and Source Code Pro are bundled as WOFF2 assets from their locked `@fontsource-variable` packages. All use the SIL Open Font License 1.1. The original licence and copyright notices are retained under `public/assets/licenses/` and copied into every production build. CSS uses `font-display: swap` and system fallbacks. The UI makes no runtime requests to a font CDN.

The npm lockfile records the exact versions and integrity hashes for React, Radix Dialog, ECharts, Lucide and build/test dependencies. Their package distributions retain their respective licence notices.
