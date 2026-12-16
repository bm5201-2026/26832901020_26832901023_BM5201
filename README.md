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

Resmî eğitim kümesindeki makale kimliklerini sıralayıp 42 tohumuyla 53 makaleyi yerel doğrulamaya ayırıyoruz. Bir makalenin tüm soruları aynı kümede kalıyor. Resmî test sorularının kanıt etiketleri yayımlanmadığı için yöntemleri yerel doğrulama kümesinde karşılaştıracağız.

## Yerelde çalıştırma

Python 3.10 veya üzeri bir ortamda proje kökünden çalıştırın.

```bash
python -m pip install -r requirements.txt
python src/dataset_analysis.py
```

PyCharm’da [dataset_analysis.py](src/dataset_analysis.py) dosyasını çalıştırınca sonuçlar konsolda görünür. Grafikler outputs/figures/ altına üç PNG, tablolar outputs/tables/ altına beş CSV olarak kaydedilir. Tekrar çalıştırınca aynı dosyalar güncellenir.

## Bulgular ve sonraki deneyler

630 cevaplanabilir eğitim sorusunun 429'u görsel ve metin gerektiriyor. Bu nedenle paragraf ve görsel adaylarının başarısını ayrı inceleyeceğiz. Eğitimdeki 14.160 paragrafın 450'si en az bir kez kanıt olarak etiketli. Aday havuzuna tüm paragrafları alacağız.

Eğitimdeki 1.412 tablo ve 988 şeklin dağılımına göre 50 görsellik pilot için 29 tablo ve 21 şekil öneriyoruz. PaddleOCR PP-OCRv6 Small ile çıkarılacak metnin katkısını BM25 üzerinde ölçeceğiz. Ödev 2 için Ettin 17M, Ettin 32M ve MiniLM yeniden sıralayıcı adaylarıdır. Henüz OCR, BM25 veya yeniden sıralama puanı raporlanmadı.

## İlerleme ve kaynaklar

- 16 Aralık 2026 — Veri doğrulama, makale bazlı ayrım, soru, paragraf ve görüntü analizi ve sonuçların CSV ve PNG olarak kaydedilmesi.
- Veri ve etiket şeması yukarıdaki SciVQA veri kartına dayanır.
- Python araçları arasında pandas, NumPy, Matplotlib, ve Pillow yer alır. Kod geliştirme, veri kontrolü ve Türkçe rapor taslağında OpenAI Codex desteği kullanıldı.
