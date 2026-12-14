<!-- SPDX-License-Identifier: MIT-0 -->
# Bundled ReShade shaders

Unmodified, permissively licensed ReShade FX shaders shipped with refrakt so
common ReShade presets work without downloads. Installed to
`<datadir>/refrakt/fx-bundled/` and registered as a default shader root
(chain names `fx:<repo>/Shaders/...:<Technique>`, the same names `refrakt fx
fetch` produces). Each directory keeps its upstream licence file; per-file
licences and copyright are recorded in REUSE.toml and THIRD_PARTY.md.
Refresh with `tools/fx-bundle-update.sh`. Everything else (qUINT, iMMERSE,
AstrayFX, the rest of crosire/reshade-shaders, CRCGI, ...) is bring-your-own:
see docs/fx.md.
