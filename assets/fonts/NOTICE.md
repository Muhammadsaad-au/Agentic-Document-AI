# Vendored fonts

These are redistributed under the SIL Open Font License 1.1, which permits
bundling and redistribution provided the fonts are not sold on their own and
the license notice travels with them.

| File | Family | Source | License |
|---|---|---|---|
| `NotoNaskhArabic.ttf` | Noto Naskh Arabic | github.com/notofonts/arabic | OFL 1.1 |
| `Amiri-Regular.ttf` | Amiri | github.com/aliftype/amiri | OFL 1.1 |
| `NotoNastaliqUrdu.ttf` | Noto Nastaliq Urdu | github.com/notofonts/nastaliq | OFL 1.1 |

Full license text: https://openfontlicense.org

They are used only to render the synthetic Urdu corpus. The Nastaliq face is
vendored but currently unused: shaping it needs a Pillow build with Raqm, which
this environment lacks (see `docs/adr/0003-urdu-naskh-fallback.md`). It is kept
so the corpus can be regenerated in Nastaliq once that dependency is available.

Latin fonts are not vendored - the corpus generator discovers whatever is
installed on the host, so output varies slightly by machine while the ground
truth stays exact.
