# Konak boru hattı

`config.yaml` → tüm ayarlar. `build_konak.py` → iki aşama.

| Ne değişti? | Ne yapılır | Süre |
|---|---|---|
| Eşik, sınıf eşlemesi, A1 kategorileri, B3/B6 eşlemesi, C1 yöntemi, B5 ölçütü | `config.yaml` düzenle → `python build_konak.py --stage gosterge` | ~2 sn |
| Alan (ilçe/mahalle listesi), tampon, kaynak dosya, kaldırım/şerit varsayımı | `config.yaml` düzenle → `--stage all` | ~30 sn |
| Yeni gösterge | `stage_ham` içine ham sütun, `stage_gosterge` içine sınıf ekle | — |
| Sonucu eski sürümü bozmadan denemek | `config.yaml`'ı kopyala (`config_v2.yaml`), `surum` ve `cikti`'yi değiştir, `--config config_v2.yaml` | — |

Çıktı katmanları: `mahalle`, `bina_ham`, `yol_ham` (sürekli ham değerler), `bina`, `yol` (ham + 1–5 sınıf), `_meta` (config kopyası, tarih, sayımlar).
Ham veri (`03_raw_data/`) hiçbir aşamada değiştirilmez. Kolon dokümanı: `04_processed_data/konak/KOLONLAR.md`.

## Morfoloji ve ağ ölçütleri (v4)

`config.yaml` → `morfoloji:` ve `ag:` blokları (`etkin: false` ile kapatılır). `morfoloji.py` + `planx_engine/` (PlanX motorunun saf NumPy kopyası).

| Katman | Ölçütler |
|---|---|
| `bina` | `cephe_uzunluk_m`, `derinlik_m` (en yakın sokak yönüne göre), `bl_uzunluk_m/genislik_m/yonelim_deg`, `sokak_aci_farki_deg`, `ipq`, `dis_bukeylik`, `uzama`, `kose_sayisi`, `ortak_duvar_orani`, `zarf_bina_n`, `yukseklik_m`, `dikeylik`, `hw_orani`, `ada_gsi/fsi/osr/L`, `parsel_vekil_alan_m2`, `parsel_gar/far` |
| `yol` | `nain_/nach_` (400, 800, n), `betweenness_`, `harmonic_`, `reach_*`, `gravity_*` (400, 800 m) |
| `ada` | yol eksenli ada poligonları ve GSI/FSI/OSR/L |

Süre: `ham` aşaması ≈ 20 dk (açısal analiz ağırlıklı); `gosterge` aşaması 3 sn. Ağ ölçütleri gerekmiyorsa `ag.etkin: false` ile ≈ 2 dk.
