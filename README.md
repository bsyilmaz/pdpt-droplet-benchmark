# PDP-T ALNS — DigitalOcean Benchmark Çalıştırma (İnceleme için)

Bu repo, **droplet'te (DigitalOcean sunucusunda) çalıştıracağımız benchmark'ın birebir
kodunu ve komutlarını** içerir. Amaç: bir arkadaşın "bu sunucuda koşacak şeyler doğru mu?"
diye kontrol edebilmesi.

> Proje: **Transfer-Aware ALNS for the Pickup and Delivery Problem with Transshipments (PDP-T / PDPTW-T)**
> Atanan makale: Lyu & Yu (2023), *EJOR* 305, 260–270. Veri seti: Mendeley `w925jygjct`.

---

## Ne çalışacak? (özet)

Tek komut her şeyi yapıyor: **`code/scripts/run_full_do.sh`**

```bash
cd code
bash scripts/run_full_do.sh /root/w925jygjct-2.zip 4 42,1,7
#                            ^veri seti zip      ^4 paralel parça  ^seed'ler
```

Bu script sırayla:
1. **Prep:** Zip'i açar, 600 instance'ı (240 PDP-T + 360 PDPTW-T) JSON'a çevirir, yayınlanmış
   Gurobi optimumlarını parse eder (`Gurobi-PDPT-Lyu.txt`, `Results-PDPTWT.txt`).
2. **Main pass:** ALNS'i `plan=full-with-pdptw`, `seeds=42,1,7` ile çalıştırır — işi **4 parçaya
   (shard)** böler, her parça ayrı CPU çekirdeğinde paralel koşar.
3. **Ablation pass:** Aynı koşuyu transfer-aware operatörler **KAPALI** halde tekrar yapar
   (yeniliğin katkısını ölçmek için eşli karşılaştırma).
4. **Merge + Summary:** Tüm shard CSV'lerini `results/lyu_results.csv` olarak birleştirir,
   özet basar (mean gap, exact optima sayısı, ablation farkı, vb.).

**Resume-safe:** Sunucu çökse / yeniden başlatılsa bile aynı komut kaldığı yerden devam eder
(biten `(instance, seed, ablation)` üçlüleri atlanır).

**Bağımlılık yok:** Çekirdek tamamen saf Python standart kütüphane — droplet'te `pip install`
gerekmez (grafikler atlanır: `--skip-plots`).

---

## Droplet adımları (yapacağımız)

```bash
# 1) Mac'ten sunucuya yükle
scp /tmp/pdpt_code.tar.gz ~/Downloads/w925jygjct-2.zip root@<IP>:/root/

# 2) Sunucuda
ssh root@<IP>
cd /root && tar -xzf pdpt_code.tar.gz && apt-get install -y unzip tmux
cd code && tmux new -s bench
bash scripts/run_full_do.sh /root/w925jygjct-2.zip 4 42,1,7
# Ctrl-B sonra D ile tmux'tan çık (koşu devam eder)

# 3) İzleme
tail -f results/log_main_shard0.txt
cat results/lyu_results_shard*.csv | grep -c PDPT   # biten koşu sayısı

# 4) Bitince sonucu indir (Mac'te)
scp root@<IP>:/root/code/results/lyu_results.csv ~/Downloads/lyu_results_FULL.csv
```

---

## Arkadaşa: NEYİ kontrol et?

İncelenecek ana dosyalar:

| Dosya | Ne yapar / neye bak |
|---|---|
| `code/scripts/run_full_do.sh` | Orkestrasyon: prep → 4 shard main → 4 shard ablation → merge → summary. Paralellik + resume mantığı doğru mu? |
| `code/scripts/run_lyu_benchmark.py` | Asıl pipeline. **Yeni eklenenler:** `--shard I/N` (işi parçalara böler), `--prepare-only`, conversion'da skip-if-exists. `run_benchmark()` içindeki shard modülo bölmesi ve `parse_optima` / gap hesabı doğru mu? |
| `code/pdpt/alns.py` | ALNS ana döngüsü (SA kabul, adaptif ağırlıklar, ceza ağırlıkları). |
| `code/pdpt/operators.py` | 5 destroy + 4 repair operatörü (2'si transfer-aware novelty). |
| `code/pdpt/evaluator.py` | Kısıt/feasibility ve maliyet hesabı (kapasite, precedence, sync, zaman penceresi C9). |
| `code/tests/` | `python3 -m pytest -q` → 11 test geçmeli. |

**Hızlı doğrulama (arkadaş kendi makinesinde, ~1-2 dk):**
```bash
cd code
python3 -m pytest -q                                   # 11 passed beklenir
python3 main.py                                         # tiny instance, ALNS koşar
# Küçük gerçek alt küme (zip ile, hızlı):
python3 -m scripts.run_lyu_benchmark --zip ../w925jygjct-2.zip --out-dir /tmp/t --plan pdptw --seeds 42 --skip-plots
```

**Özellikle bakılması istenenler:**
- Shard bölmesi işi **çakışmadan** ve **eksiksiz** paylaştırıyor mu? (her `(instance, seed)` tam bir kez)
- `full-with-pdptw` planı gerçekten 600 instance'ı kapsıyor mu (240 PDP-T + 360 PDPTW-T)?
- PDPTW-T instance'larında zaman penceresi kısıtı (C9) açılıyor mu? (config "PDPTW" ile başlıyorsa)
- Gap = `(bulunan - optimum) / optimum * 100` doğru mu; optimum yoksa boş bırakılıyor mu?
- Ablation gerçekten transfer-aware operatörleri kapatıyor mu (`disable_transfer_aware`)?

---

## Notlar
- `w925jygjct-2.zip` = orijinal Mendeley veri seti (referans amaçlı burada).
- Süre: full + ablation + 3 seed, 4 vCPU'da paralel ≈ **2.5–4.5 gün** (R20–R30 büyük instance'lar yavaş).
  Daha hızlı tam sonuç için önce tek seed: `bash scripts/run_full_do.sh /root/w925jygjct-2.zip 4 42`.
