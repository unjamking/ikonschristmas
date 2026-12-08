# IKONS Christmas 2026 — Christmas Tree: Technical Report

## Deliverables (`dist/`)

| File | What |
|---|---|
| `ikons_christmas_tree.blend` | Master project, 5.3 MB. Full-geometry needles, studio + cinematic lighting rigs, 8 cameras. All textures and the reflection HDRI are packed inside. |
| `ikons_christmas_tree.glb` | Web asset, 2.8 MB. 263k triangles, 30 draw calls, GPU-instanced. |
| `ikons_wish_ornaments.glb` | Wish ornament library: 44 variants in 18 families (1.3 MB). Swatch: `renders/wish_ornament_variants.png`. |
| `ikons_tree_ornament_positions.json` | 538 wish slots, plus the positions of the static ornaments, bows and lights. |
| `ikons_christmas_tree_preview.png` | Final render, cinematic cabin lighting (1440×1800). |
| `ikons_christmas_tree_preview_studio.png` | Final render, neutral studio. |
| `textures/` | Bark albedo/normal (512²) and needle-card albedo/normal (1280×768) as PNG. The GLB embeds them as WebP. |
| `../renders/qc_*` | QC angles: front, side, three-quarter, foliage close-up, ornament close-up, bow close-up. Each in both rigs where it applies. |
| `../renders/iterations/` | Every intermediate QC render, v1 → v18. |

The asset is fully procedural and seeded (`SEED = 2026`). To rebuild everything in about 20 s:

```
blender -b --factory-startup -P tree/build_tree.py
blender -b dist/ikons_christmas_tree.blend -P tree/render.py -- --rig cine --cams Cam_Hero --samples 256
```

Viewer and integration test: serve the repo root (`python3 -m http.server`) and open `/web/`. It has buttons to add 1, 50 or all wishes, plus hover picking.

## Scale, axes, hierarchy

- Metres. Trunk base centre at the origin. Leader tip at 2.55 m; star tip at 2.82 m. Foliage diameter is about 1.9 m.
- The GLB is Y-up (standard glTF). The JSON uses the same space.

GLB node `IKONS_ChristmasTree` holds:

| Node | Notes |
|---|---|
| `Trunk` | Separate mesh. |
| `Branches` | Separate mesh. |
| `Foliage` | 9 instanced card meshes, 10,916 instances. |
| `Star` | Separate node, so it can be animated on its own. |
| `StarMount` | |
| `FairyLights` | `Bulb_WarmWhite` and `Bulb_Gold` as separate materials (twinkle them independently), sockets, and `Wire`. |
| `Ornaments` | 76 curated static ornaments: bodies, caps, threads. |
| `Decorations` | 7 velvet bows. |
| `TreeSkirt`, `SkirtTrim` | Hide these if the cabin has its own base. |

## Polygon budget

| Part | Master (.blend) | Web (.glb) | Web technique |
|---|---:|---:|---|
| Foliage | 1,752,088 (geometric needles) | 65,496 | Baked 3-plane cards |
| Static ornaments (bodies) | 85,344 | 52,544 | 24×14 lathe |
| Branches | 31,176 | 31,176 | |
| Bulbs + sockets | 42,330 | 42,330 | |
| Ornament caps + threads | 26,144 | 26,144 | |
| Bows | 15,680 | 15,680 | |
| Skirt + trim | 9,792 | 17,856 | Solidify applied |
| Wire, trunk, star | 11,672 | 12,072 | |
| **Total** | **1,974,226** | **263,298** | |

The web unique geometry is about 67k triangles. Everything else is GPU instancing (`EXT_mesh_gpu_instancing`), which three.js loads as `InstancedMesh`.

## Materials

The GLB uses glTF PBR only.

| Material | Setup |
|---|---|
| Needles (master) | Vertex colour in 3 depth tones (inner / mid / outer, with new-growth tips). Roughness 0.52. |
| NeedleCards (web) | Baked albedo + normal atlas. `alphaMode: MASK`, double-sided. Depth tint in `COLOR_0`. Matte (roughness 0.78). |
| Bark | Tileable FFT-noise albedo + normal (generated, 512²). Shared by trunk and branches. |
| Gold_Polished, Champagne_Satin, Cap_BrushedGold | Metallic. Roughness 0.13 / 0.26 / 0.32. |
| RedGlass_Lacquer, Green_Lacquer, Red_Satin | Base + clearcoat (`KHR_materials_clearcoat`). |
| Velvet_Burgundy | Bows and skirt. Sheen in the master; plain deep satin on the web, because three.js sheen renders far stronger than Cycles'. |
| Bulb_WarmWhite / Bulb_Gold | Emissive. Master strength 55/46 (Cycles). The web export writes 7/6, tuned for three.js + bloom (threshold 1.0). |
| Star_Gold | Metallic gold, faceted with a bevel. Subtle emission: 0.18 master, 0.3 web. |

## Ornament attachment system

How the JSON describes a slot:

- **Fields.** Each slot has `p` (anchor on the branch), `drop` (thread length), `q` (yaw quaternion `[x,y,z,w]`), `r` (clear ball radius), `c` (resulting ball centre) and `h` (relative height).
- **Order.** Slots are in farthest-point order. Filling them in list order spreads wishes evenly over the whole tree at every count.
- **Variety.** 18 families: ball, fluted ball, cut gem, spiral olive, star, snowflake, bell, heart, crescent moon, pine cone, log cabin (lit windows), gift box, lantern (glowing candle), clip-on bird, IKONS chevron medallion, onion finial, teardrop and twisted icicle. Each comes in 1–6 colourways, for 44 variants. Each variant is modelled to stay inside its slot's ball, and the build checks every vertex (`fit_error`).
- **Variant fields.** `family`; `w`, the family weight (ball 3, medallion 0.25); `tail`, the room it needs below its ball in units of `r` (onion 0.75, drop 1.0, icicle 1.75); `face`, flat pieces that turn their front away from the trunk; `clip`, the bird, which sits at `c` with no cap or thread. A slot takes a variant only if `slot.t ≥ tail`.
- **Placing a wish.** Put the chosen `Wish_<shape>_<material>` mesh plus `WishCap` (origin = top of the wire loop, modelled at `templateRadius` = 0.035) at `p − [0, drop, 0]`. Use rotation `q` and uniform scale `r / templateRadius`. Draw the thread as a unit cylinder from `p`, scaled by `drop` in Y.
- **Instancing.** One `InstancedMesh` per variant, plus shared caps and threads. Materials are real PBR, not tints. `web/index.html` picks the least-used variant that fits each slot, so any count looks evenly mixed. Open `web/?bare&wishes=999` to see the website build filled.

How slots are generated:

1. **Probe.** Rays march inward from the foliage surface on a height × azimuth grid. One nearest-needle query gives the largest ball that fits there.
2. **Clearance.** The ball must touch the foliage, so it isn't floating. Its core (45 % radius) and its outward-facing shell must be needle-free. The hidden back hemisphere may rest on needles, as a real bauble does. It must also clear woody branches, bulbs, wire and bows. Its anchor must be hidden inside the needles.
3. **Selection.** Blue-noise selection: no two balls closer than r₁ + r₂ + 12 mm.
4. **Curated decor first.** The 76 static ornaments are picked first from the large slots, in three size tiers: 16 hero (12 cm), 32 medium, 28 accents.
5. **Wish slots.** Wishes then pack around them, with balls capped at r = 3.4 cm. A capped ball is internally tangent at the top to the validated bigger one, so it stays inside clear space.

**Capacity: 538 wish slots.** That is close to the physical limit for 5–7 cm baubles on a 2.6 m tree; the fully filled tree is shown in `web/?wishes=999`. For more wishes, either:
- lower `WISH_MAX` in `build_tree.py` and rebuild (smaller balls, more slots), or
- rotate featured/recent wishes through the slots on the site.

## Optimisation decisions

- **Two foliage representations from one source.** The master keeps true needles: 3 sprig shapes × 3 tones, instanced. The web uses cards rendered from those same sprigs: orthographic top, side and end-on views into one atlas, with camera-space normals as a tangent-space normal map and colour bled into the transparent texels to avoid mip halos. 27× fewer triangles.
- **Three card planes, not two.** With two planes, horizontal cards vanish at eye level and radial twigs show their vertical card edge-on. Browser QC showed a see-through skeleton until the end-on plane was added.
- **Baked depth tint.** Real-time rendering has no foliage AO, so interior cards are tinted 0.22, mid 0.5 and outer 0.85. Depth is measured against the measured canopy surface, not the theoretical envelope.
- **Draw calls.** Instancing everything repeated gives 30 draw calls.
- **Textures.** WebP inside the GLB: 500 KB of textures in total.
- **Not applied.** No Draco/meshopt compression, so the site needs no decoder. If wanted: `npx @gltf-transform/cli meshopt` cuts roughly 40 % more.

## QC iteration log (abridged)

| Version | Found | Fixed |
|---|---|---|
| v1 | Sparse, see-through, bare sticks | Denser twig structure; 3× needle coverage |
| v2–v3 | Only 36 wish slots; bottom ornaments dangling in a row | Thread drops; hemisphere-aware clearance; surface-probe slot generation |
| v4–v6 | Decor tiny and uniform, reading as "sprinkles" | Three size tiers with curated spacing; larger star and bows |
| v7–v8 | Needles piercing the bow; loops read as an outline | Bows placed before foliage, with needles carved from the bow volume; fuller 4-loop bow, domed knot, twisted tails |
| v9 | Star a sliver from the side; no base | Deeper faceted star; draped velvet skirt with trim |
| v10–v15 | Cinematic lighting flat and frontal, with spill pools | Side fireplace key; tight rim spot; lights hidden from the camera |
| Web QC (Chrome, WebGL) | Bloom wash; grey skeleton foliage; pink velvet | Web emissive levels; 3-plane cards + depth tint + matte; sheen off |

## Known limitations

- **Star.** It is a front-facing 5-point star. From a pure side view it reads as a faceted diamond. On the site, either rotate it slowly (it is its own node) or face it to the camera.
- **Lighting is the site's job.** The GLB carries no lights. Use an env map (the viewer uses `RoomEnvironment` at 0.45) plus bloom; without bloom the bulbs read as dots.
- **No ornament LOD.** Static ornament bodies use the same 24×14 lathe at every distance. Add LOD only if profiling on mobile shows it is needed.
