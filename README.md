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

## BM25Plus ve resmî değerlendirme

Proje kökünde sırasıyla şu komutları çalıştırabilirsiniz.

```bash
python src/bm25_baseline.py
python src/bm25_grid.py
python src/score_bm25.py
```

İlk komut varsayılan sıralamayı, ikincisi eğitimde 35 ayarın Recall@10 karşılaştırmasını üretir. Son komut [eğitim tablosundan](outputs/bm25_grid/train_grid.csv) en iyi ayarı okuyarak her iki modeli aynı 212 doğrulama sorusunda değerlendirir. Tablo hazırsa son komut yeterlidir.

[Codabench SciVQA 2027](https://www.codabench.org/competitions/18752/) paketinden (scoring_program-15102.zip) yalnızca eval_retrieval.py ve utils.py kullanıldı. src/official_scoring/ içinde tek uyarlama utils modülünün göreli içe aktarımıdır. answer sütunu kullanılmaz. outputs/official_validation/ altında her ayar için predictions ve scores dosyaları ile comparison.csv üretilir. Bunlar yerel doğrulama çıktılarıdır.

| BM25Plus Top-2 | Açık uçlu F1 | İkili F1 | Çoktan seçmeli F1 | Makro F1 | Cevapsız doğruluğu |
|---|---:|---:|---:|---:|---:|
| Varsayılan (1,5 ve 0,75) | 0,5189 | 0,4975 | 0,5157 | 0,5107 | 0 |
| Seçilen (2,5 ve 1) | 0,5528 | 0,5711 | 0,5535 | 0,5591 | 0 |

Eğitimde 630 cevaplanabilir sorunun 572’sinin iki kanıtı vardı. Bu nedenle ilk karşılaştırmada iki aday seçtik. Makro F1, 159 cevaplanabilir sorunun ortalamasıdır. Sabit Top-2 boş liste üretemediği için 53 cevapsız sorudaki doğruluk sıfırdır. Windows OCR ile 50 görselde ön deneme yapıldı. Sıralama yalnızca makale paragraflarını ve görsel açıklamalarını kullanır.

## İlerleme ve kaynaklar

- 16 Aralık 2026 — Veri doğrulama, makale bazlı ayrım, soru, paragraf ve görüntü analizi ve sonuçların CSV ve PNG olarak kaydedilmesi.
- Veri ve etiket şeması yukarıdaki SciVQA veri kartına dayanır.
- Python araçları arasında pandas, NumPy, Matplotlib, ve Pillow yer alır. Kod geliştirme ve veri kontrolünde  OpenAI Codex desteği kullanıldı.
