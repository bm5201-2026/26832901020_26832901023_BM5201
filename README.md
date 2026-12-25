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

Komutları bu README ile aynı klasörden çalıştırın. Bu bilgisayarda PyCharm için bu klasördeki `.venv\Scripts\python.exe` yorumlayıcısını seçebilirsiniz. Kod, `data/raw/train/images.zip` dosyasını proje klasöründe ve üst klasörlerde arar. Çıktılar bulunan `data/` klasörünün yanındaki `outputs/` dizinine yazılır.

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

## Hazır modellerle yeniden sıralama

BM25'in aday listesini hazır reranker modelleriyle yeniden sıralıyoruz. Modeller: [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) ve [Ettin reranker](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) ailesinden 17M, 32M, 68M ve 150M. Görseller başlık yazılarıyla temsil edilir.

```bash
python src/candidates.py      # aday listeleri (CPU)
python src/rerank.py          # model puanları (GPU varsa kullanılır)
python src/rerank_eval.py     # ayar seçimi ve resmî değerlendirme (CPU)
```

- [candidates.py](src/candidates.py): Her soru için makalenin tüm görsellerini ve BM25'in en iyi 10 paragrafını aday olarak alır. Bu liste eğitimde kanıtların %96,37’sini, doğrulamada %98,42’sini içerdi.
- [rerank.py](src/rerank.py): Adayları modellerle puanlar. Belirli modeller için `--models ettin_68m ettin_150m`. Puanı hazır olan model ve ayrım atlanır.
- [rerank_eval.py](src/rerank_eval.py): Her model için yalnız model puanını ve BM25 ile ağırlıklı birleşimini değerlendirir. Ağırlık ve kanıt seçim kuralı yalnız eğitimde seçilir. Doğrulama resmî puanlayıcıyla bir kez ölçülür ve BM25'e göre fark makale düzeyinde bootstrap ile raporlanır. Çıktılar outputs/rerank/ altındadır.

## Ettin 17M ince ayarı

[finetune.py](src/finetune.py) eğitim makalelerinin 168’ini (672 soru) ağırlıkları güncellemek, 42’sini (168 soru) epoch ve sıralama ayarlarını seçmek için kullanır. Ayrım makale bazındadır ve rastgelelik tohumu 42’dir. 53 makalelik yerel doğrulama kümesi bu seçimlerin dışında tutulur.

Her turda 1.022 doğru soru–kanıt çiftini koruduk. Cevaplanabilir her soruda BM25+ sırasındaki ilk üç yanlış adayı ve kalanlardan rastgele bir adayı aldık. Cevapsız sorularda ilk iki adayı negatif olarak kullandık. Böylece her turda 2.352 negatif dahil toplam 3.374 çiftle eğitim yaptık.

Ettin 17M'in tüm ağırlıklarını AdamW ve ikili çapraz entropiyle güncelledik. Öğrenme oranı 0,00002, etkin grup büyüklüğü 16 idi. Epoch seçiminde yalnızca model skorunu ve görsel öncelikli seçim kuralını kullandık. İki tur üst üste iyileşme olmazsa eğitimi durduracak şekilde en fazla beş tur planladık. Geliştirme F1'i %58,81’den %70,08’e yükseldi. En iyi sonuç beşinci turda alındı.

### Yerel doğrulama sonuçları

Aşağıdaki karşılaştırmada her modelin BM25+ ağırlığını ve seçim kuralını aynı 42 geliştirme makalesinde seçtik. Bu yüzden birleşik sonuçlar, ayarları 210 makalede seçen `rerank_eval.py` çıktısından farklı olabilir. Tablodaki makro F1, cevaplanabilir 159 sorunun ortalamasıdır. Bu aşamada her soruya iki kanıt döndürülür.

| Model | Tek başına F1 (%) | BM25+ ile F1 (%) |
|---|---:|---:|
| BM25+ | 64,88 | — |
| MiniLM-L6 | 58,30 | 61,80 |
| Ettin 17M | 65,26 | 66,21 |
| Ettin 32M | 64,63 | 66,21 |
| Ettin 68M | 65,51 | 66,46 |
| Ettin 150M | 67,15 | 68,09 |
| **İnce ayarlı Ettin 17M** | **68,30** | **74,47** |

%30 BM25+ ve %70 ince ayarlı Ettin 17M birleşimi, aynı ağırlıklarla kullanılan hazır 17M'e göre 8,26 yüzde puan kazandırdı. Makale bazında 10.000 tekrarlı eşleştirilmiş bootstrap ile %95 güven aralığı 4,59–11,89 yüzde puandı. Yalnızca 17M için ince ayar tamamlandı.

### Cevapsız soru kararı

[answerability.py](src/answerability.py) ham model puanlarını, puan farklarını, soru uzunluğunu ve kelime örtüşmesini kullanır. Geliştirme kümesinde sınıflandırıcılar için makale bazlı beş katlı çapraz doğrulama uyguladık. Yöntem ve eşiği dengeli doğruluğa göre seçtik.

| Yöntem | Cevaplanabilir F1 (%) | Cevapsız doğruluğu (%) | Yanlış boş bırakılan soru |
|---|---:|---:|---:|
| Her zaman iki kanıt | 74,47 | 0,00 | 0 |
| Skor eşiği | 61,19 | 81,13 | 30 |
| Lojistik regresyon | 59,50 | 90,57 | 35 |
| Rastgele orman | 68,18 | 81,13 | 15 |

Geliştirmede seçilen lojistik regresyon, doğrulamada 53 cevapsız sorunun 48’ini doğru belirledi. Ancak 35 cevaplanabilir soruyu da boş bıraktı. Rastgele orman bu hatayı 15 soruya düşürdü. Sonuçlar yerel doğrulamaya aittir. Yarışma testinde yalnızca tahmin üretildi.

### İnce ayarı yeniden çalıştırma

Önce aday listeleri, hazır modelin doğrulama ve test skorları ile yerel model önbelleği hazır olmalıdır. Eğitim çevrimdışı çalışır. Mevcut çıktıları korumak istiyorsanız yeniden çalıştırmadan önce `outputs/finetune/` klasörünü yedekleyin.

```bash
python src/finetune.py --models ettin_17m --device cpu
```

Bu komut cevaplanabilirlik değerlendirmesini de çalıştırır. Model adı verilmezse 17M ve 150M sırayla eğitilir. Bu deneyde Python 3.11, PyTorch 2.10.0+cpu, transformers 5.7.0 ve sentence-transformers 5.7.0 kullanıldı.

- `outputs/finetune/ettin_17m/` altında epoch geçmişi, seçilen ayarlar, en iyi ağırlıklar ve tahminler bulunur.
- `comparison.csv` çalıştırılan modellerin hazır ve ince ayarlı sonuçlarını, `decision_validation.csv` cevaplanabilirlik sonuçlarını içerir.
- Tüm hazır modellerle yapılan ek karşılaştırma `matched_comparison.csv` ve `matched_bootstrap.json` dosyalarına ayrı olarak kaydedildi. Bu iki dosya standart eğitim komutuyla üretilmez.

## İlerleme ve kaynaklar

- 16 Aralık 2026 — Veri doğrulama, makale bazlı ayrım, soru, paragraf ve görüntü analizi ve sonuçların CSV ve PNG olarak kaydedilmesi.
- 21 Aralık 2026 — BM25 baseline revizyonu: türlerin kendi uygulamamızla karşılaştırılması, genişletilmiş k₁ aralığı, F1 ile seçim ve görsel öncelikli kanıt seçimi.
- Veri ve etiket şeması yukarıdaki SciVQA veri kartına dayanır.
- Python araçları arasında pandas, NumPy, Matplotlib, ve Pillow yer alır.
