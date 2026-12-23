# SciVQA 2027 · Evidence Retrieval

BM5201 Data Mining dönem projesinde her soru için ilgili makaledeki destekleyici tablo, şekil ve paragrafları bulmayı amaçlıyoruz. Cevap üretimi kapsam dışındadır.

## Grup Üyeleri

| Ad Soyad | Öğrenci No | GitHub |
|---|---|---|
| Aleyna İzgi | 26832901020 | [aley22](https://github.com/aley22) |
| Zeynep Saliha Sertçelik | 26832901023 | [deafiduck](https://github.com/deafiduck) |

## Veri ve değerlendirme

[SciVQA 2027](https://huggingface.co/datasets/katebor/SciVQA-2027) veri sürümü `3a037ae893ecb5013a2bd1966554b11a8c615a02`. Veri setinin data/train ve data/test klasörleri yerelde data/raw/ altında bulunmalıdır. Her bölümde images.zip, context/ ve ilgili main_data JSON dosyası gerekir. Arşivleri açmaya gerek yoktur.

| Küme | Makale | Soru | Görsel |
|---|---:|---:|---:|
| Eğitim | 210 | 840 | 2.400 |
| Doğrulama | 53 | 212 | 551 |
| Test | 112 | 448 | 1.355 |

Resmî eğitim kümesindeki makale kimliklerini sıralayıp 42 tohumuyla 53 makaleyi yerel doğrulamaya ayırıyoruz. Bir makalenin tüm soruları aynı kümede kalıyor. Resmî test sorularının kanıt etiketleri yayımlanmadığı için yöntemleri yerel doğrulama kümesinde karşılaştırıyoruz.

## Yerelde çalıştırma

Python 3.10 veya üzeri bir ortamda proje kökünden çalıştırın.

```bash
python -m pip install -r requirements.txt
python src/dataset_analysis.py
```

PyCharm’da [dataset_analysis.py](src/dataset_analysis.py) dosyasını çalıştırınca sonuçlar konsolda görünür. Grafikler outputs/figures/ altına üç PNG, tablolar outputs/tables/ altına beş CSV olarak kaydedilir. Tekrar çalıştırınca aynı dosyalar güncellenir.

## BM25 baseline ve resmî değerlendirme

Proje kökünde sırasıyla şu komutları çalıştırabilirsiniz. İlk adım için önce `python src/dataset_analysis.py` çalışmış olmalıdır, çünkü makale ayrımı dosyaları orada üretilir.

```bash
python src/bm25_experiments.py
python src/score_bm25.py
```

- [bm25.py](src/bm25.py): Beş BM25 türünü (kendi Lucene IDF'li BM25, Okapi, rank_bm25 BM25Plus, Lv ve Zhai BM25+, düzeltilmiş BM25L) aynı tokenizasyon ve aday kümesiyle hesaplar. İki kanıt seçim kuralı içerir: ilk iki aday ve en iyi görsel ile kalan en iyi aday.
- [bm25_experiments.py](src/bm25_experiments.py): Önce kendi hesabımızın rank_bm25 0.2.2 ile aynı sıralamayı verdiğini doğrular. Ardından 5 tür, 60 (k₁, b) ayarı ve 2 kuralı eğitimdeki 630 cevaplanabilir soruda tarar. Ayarı eğitimdeki ortalama F1'e göre seçer. Doğrulamayı seçimden sonra bir kez açar. Çıktılar outputs/bm25/ altındadır.
- [score_bm25.py](src/score_bm25.py): Seçilen ayarı ve önceki iki ayarı resmî puanlayıcıyla 212 doğrulama sorusunda değerlendirir.
- [bm25_demo.py](src/bm25_demo.py): Tek bir makalede seçilen ayarla etkileşimli sıralama gösterir.

rank_bm25 0.2.2'de BM25Plus'ın δ terimi her adaya eklendiği için sıralamayı değiştirmez. BM25L'de ise terim frekansı fazladan bir kez çarpılır. Bu nedenle tüm türleri kendimiz hesaplıyoruz. Kütüphane yalnızca eşdeğerlik kontrolünde kullanılıyor.

[Codabench SciVQA 2027](https://www.codabench.org/competitions/18752/) paketinden (scoring_program-15102.zip) yalnızca eval_retrieval.py ve utils.py kullanıldı. src/official_scoring/ içinde tek uyarlama utils modülünün göreli içe aktarımıdır. answer sütunu kullanılmaz. outputs/official_validation/ altında her ayar için predictions ve scores dosyaları ile comparison.csv üretilir. Bunlar yerel doğrulama çıktılarıdır.

| Ayar | Açık uçlu F1 | İkili F1 | Çoktan seçmeli F1 | Makro F1 | Cevapsız doğruluğu |
|---|---:|---:|---:|---:|---:|
| rank_bm25 BM25Plus, ilk iki aday, varsayılan (1,5 ve 0,75) | 0,5189 | 0,4975 | 0,5157 | 0,5107 | 0 |
| rank_bm25 BM25Plus, ilk iki aday, önceki seçim (2,5 ve 1) | 0,5528 | 0,5711 | 0,5535 | 0,5591 | 0 |
| **BM25+ (Lv ve Zhai), en iyi görsel + kalan en iyi aday (5 ve 1)** | **0,6566** | **0,6516** | **0,6384** | **0,6488** | 0 |

Eğitimde 630 cevaplanabilir sorunun 572’sinin iki kanıtı vardı. Bu nedenle iki aday seçiyoruz. Kanıtı olan her eğitim sorusunda en az bir görsel bulunduğu için yeni kural ilk sıradaki görseli her zaman seçer. Son satırdaki ayar yalnızca eğitim F1'ine göre seçildi. Makro F1, 159 cevaplanabilir sorunun ortalamasıdır. Sabit Top-2 boş liste üretemediği için 53 cevapsız sorudaki doğruluk sıfırdır. Windows OCR ile 50 görselde ön deneme yapıldı. Sıralama yalnızca makale paragraflarını ve görsel açıklamalarını kullanır.

## Hazır reranker modelleri (eğitimsiz)

BM25'in aday listesini hazır, eğitilmemiş reranker modelleriyle yeniden sıralıyoruz. Modeller: [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) ve [Ettin reranker](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) ailesinden 17M, 32M, 68M ve 150M. Görseller başlık yazılarıyla temsil edilir.

```bash
python src/candidates.py      # aday listeleri (CPU)
python src/rerank.py          # model puanları (GPU varsa kullanılır, 4 GB yeterli)
python src/rerank_eval.py     # ayar seçimi ve resmî değerlendirme (CPU)
```

- [candidates.py](src/candidates.py): Her soru için makalenin tüm görsellerini ve BM25'in en iyi 10 paragrafını aday olarak alır. Eğitimde bu liste kanıtların %97,15'ini içerir (BM25'in ilk 20 adayında %84,98).
- [rerank.py](src/rerank.py): Adayları modellerle puanlar. Belirli modeller için `--models ettin_68m ettin_150m`. Puanı hazır olan model ve ayrım atlanır.
- [rerank_eval.py](src/rerank_eval.py): Her model için yalnız model puanını ve BM25 ile ağırlıklı birleşimini değerlendirir. Ağırlık ve kanıt seçim kuralı yalnız eğitimde seçilir. Doğrulama resmî puanlayıcıyla bir kez ölçülür ve BM25'e göre fark makale düzeyinde bootstrap ile raporlanır. Çıktılar outputs/rerank/ altındadır.

## İlerleme ve kaynaklar

- 16 Aralık 2026 — Veri doğrulama, makale bazlı ayrım, soru, paragraf ve görüntü analizi ve sonuçların CSV ve PNG olarak kaydedilmesi.
- 21 Aralık 2026 — BM25 baseline revizyonu: türlerin kendi uygulamamızla karşılaştırılması, genişletilmiş k₁ aralığı, F1 ile seçim ve görsel öncelikli kanıt seçimi.
- Veri ve etiket şeması yukarıdaki SciVQA veri kartına dayanır.
- Python araçları arasında pandas, NumPy, Matplotlib, ve Pillow yer alır. Kod geliştirme ve veri kontrolünde  OpenAI Codex desteği kullanıldı.
