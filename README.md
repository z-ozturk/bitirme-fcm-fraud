# Özellik Ağırlıklı Bulanık C-Ortalamalar ile Dolandırıcılık Tespitinde Özellik Seçimi

İstanbul Üniversitesi, Bilgisayar Bilimleri Bölümü, bitirme projesi (2026–2027 güz dönemi).
Hazırlayan: Zehra Öztürk · Danışman: Doç. Dr. Ferhat Taş

Bu proje, etiket bilgisi kullanmayan **özellik ağırlıklı bulanık c-ortalamalar (FCM)** yönteminin
dolandırıcılık tespitinde değişken seçimi için kullanılıp kullanılamayacağını inceler. FCM'nin
değişken ağırlıkları, LightGBM modeli üzerinden hesaplanan **SHAP** sıralamasıyla ve **rastgele
seçimle** karşılaştırılmıştır. Çalışmada IEEE-CIS Fraud Detection veri setinin etiketli 590.540
işlemi kullanılmıştır. Veri zaman sırasına göre eğitim, doğrulama ve test dönemlerine ayrılmış,
test dönemi yalnızca bir kez açılmıştır.

Bitirme raporu, onaylandıktan sonra repoya eklenecektir. Aşağıda geçen bölüm numaraları rapora aittir.

## İçindekiler

- [Başlıca sonuçlar](#başlıca-sonuçlar)
- [Repo yapısı](#repo-yapısı)
- [Kurulum](#kurulum)
- [Verinin indirilmesi ve yerleştirilmesi](#verinin-indirilmesi-ve-yerleştirilmesi)
- [Analizin çalıştırılması](#analizin-çalıştırılması)
- [Test döneminin kilidi](#test-döneminin-kilidi)
- [Çıktılar](#çıktılar)
- [Yöntemle ilgili notlar](#yöntemle-ilgili-notlar)
- [Tekrarlanabilirlik](#tekrarlanabilirlik)
- [Veri, etik ve gizlilik](#veri-etik-ve-gizlilik)
- [Lisans](#lisans)

## Başlıca sonuçlar

Altı modelin hepsi etiketlerle eğitilen LightGBM'dir. Modeller yalnızca girdi olarak hangi değişkenleri
aldıklarında ayrılır: FCM ve SHAP yalnızca değişken sıralaması üretir, sınıflandırmayı her durumda
LightGBM yapar.

| Model | Girdi | Test AP [%95 GA] | ROC-AUC |
|---|---:|---|---:|
| Temel model (tüm değişkenler) | 431 | 0,538 [0,504; 0,572] | 0,892 |
| SHAP ilk 200 | 200 | 0,533 [0,499; 0,568] | 0,892 |
| Global FCM ilk 300 | 300 | 0,430 [0,394; 0,466] | 0,853 |
| Aile bazlı FCM ilk 300 | 300 | 0,516 [0,479; 0,554] | 0,883 |
| Global FCM ilk 300 + üyelikler | 302 | 0,432 [0,395; 0,469] | 0,853 |
| Tüm değişkenler + üyelikler | 433 | 0,537 [0,502; 0,572] | 0,893 |

AP: ortalama kesinlik (rastgele bir model test döneminde yaklaşık 0,034 alır). Güven aralıkları, test
dönemindeki 41 günün 1.000 kez yerine koyarak çekildiği gün bloğu önyüklemesiyle hesaplanmıştır.

- SHAP ile seçilen 200 değişkenle temel model arasında istatistiksel bir fark gösterilememiştir
  (Bonferroni düzeltmeli aralık [−0,0096; +0,0003]).
- Global FCM sıralaması, doğrulama döneminde denenen her değişken sayısında beş rastgele sıralamanın
  hepsinden daha düşük başarım vermiştir. Kümeler büyük ölçüde ürün ailelerini ayırmaktadır.
- Ürün ailesi içinde uygulanan FCM rastgele seçimin ortalamasının üzerinde kalmış, W ürünlerinde temel
  modelle arasında fark gösterilememiştir.
- FCM üyelik değerleri hiçbir modelde ölçülebilir bir katkı sağlamamıştır.

Bu sonuçlar tek bir veri setine ve tek bir FCM uyarlamasına dayanır. Ayrıntılar ve sınırlılıklar raporun
6. ve 7. bölümlerindedir.

## Repo yapısı

```
bitirme-fcm-fraud/
├── config.py                   Dosya yolları, değişken rolleri, eşikler, ızgaralar, tohum
├── run_*.py                    Her analiz aşamasının giriş betiği (16 betik, aşağıdaki tabloya bakın)
├── src/                        Yeniden kullanılabilir modüller
│   ├── data.py                 Verinin okunması, birleştirilmesi, zaman sıralı bölme
│   ├── eda.py                  Tanımlayıcı istatistikler ve değişken envanteri
│   ├── preprocessing.py        LightGBM için ön işleme (yalnızca eğitim döneminden öğrenilir)
│   ├── fcm_preprocessing.py    FCM için sayısal, standartlaştırılmış girdi matrisi
│   ├── weighted_fcm.py         Kısmi uzaklıklı özellik ağırlıklı FCM, m üst sınırı, Xie–Beni indeksi
│   ├── fcm_selection.py        FCM parametre seçimi ve sıralama kararlılığı (Jaccard)
│   ├── shap_selection.py       TreeSHAP sıralaması ve sıralama örtüşmesi
│   ├── modeling.py             LightGBM ayarlama, ölçütler, değişken önemi
│   ├── model_inputs.py         İlk k değişken kümeleri, FCM üyelikleri, kaydedilen seçimler
│   ├── evaluation.py           Gün bloğu önyüklemesi
│   └── plots.py                Şekiller ve tablo görselleri
├── tests/                      Birim testleri (36 test)
├── data/                       Kaggle arşivinin konacağı klasör (veri repoda yok)
├── outputs/
│   ├── tables/                 Raporda kullanılan bütün tablolar (CSV, toplu istatistikler)
│   ├── figures/                Şekiller ve tablo görselleri (PNG)
│   ├── models/                 Yalnızca seçilen parametreler ve test kaydı (JSON); modeller repoda yok
│   └── eda_summary.md          Keşifsel analizin bir sayfalık özeti
├── requirements.txt            Doğrudan bağımlılıklar (sabit sürümler)
├── requirements-lock.txt       Dolaylı bağımlılıklar dahil tam liste
└── LICENSE                     MIT lisansı (yalnızca kod için)
```

Kod, değişken adları ve kod içi açıklamalar İngilizcedir. Şekillerin içindeki etiketler de kodun
ürettiği İngilizce metinlerdir.

## Kurulum

Gereken: **Python 3.11** (sonuçlar 3.11.9 ile üretildi) ve birkaç GB boş disk. Bütün hesaplamalar 16 GB
belleğe ve 6 çekirdekli bir Intel i5-11400H işlemciye sahip bir dizüstü bilgisayarda yapılmıştır; daha az
bellekle bazı aşamalar yetmeyebilir. GPU gerekmez.

**Windows (PowerShell veya Komut İstemi):**

```
git clone https://github.com/z-ozturk/bitirme-fcm-fraud.git
cd bitirme-fcm-fraud
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

**macOS / Linux:**

```
git clone https://github.com/z-ozturk/bitirme-fcm-fraud.git
cd bitirme-fcm-fraud
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

`requirements-lock.txt` raporlanan sonuçların üretildiği sürümlerin tamamını içerir. Yalnızca doğrudan
bağımlılıkları kurmak isterseniz `requirements.txt` yeterlidir. macOS'ta LightGBM için ayrıca
`brew install libomp` gerekebilir.

Kurulumu doğrulamak için birim testlerini çalıştırın (veri gerekmez, birkaç saniye sürer):

```
python -m pytest tests -q
```

Beklenen çıktı: `36 passed`.

## Verinin indirilmesi ve yerleştirilmesi

Veri seti bu repoda **yoktur** ve eklenmemelidir. Kaggle yarışma kurallarının 7. bölümüne göre veri
yalnızca ticari olmayan amaçlarla (akademik araştırma ve eğitim dahil) kullanılabilir ve kuralları kabul
etmemiş kişilere dağıtılamaz. Veriyi her kullanıcının kendisi indirmelidir.

1. Bir Kaggle hesabıyla https://www.kaggle.com/c/ieee-fraud-detection sayfasına girin ve
   **Rules** sekmesinden yarışma kurallarını kabul edin. Kurallar kabul edilmeden indirme açılmaz.
2. Arşivi indirin. İki yol vardır:
   - **Tarayıcıyla:** **Data** sekmesindeki **Download All** düğmesi `ieee-fraud-detection.zip`
     dosyasını indirir (yaklaşık 118 MB).
   - **Kaggle komut satırı aracıyla:** `pip install kaggle` ile kurun, Kaggle hesap ayarlarından bir API
     anahtarı oluşturun ve aracın belgelerinde gösterilen yere kaydedin. Sonra repo klasöründe:
     ```
     kaggle competitions download -c ieee-fraud-detection -p data
     ```
3. Arşivi **açmadan** şu konuma koyun:
   ```
   data/ieee-fraud-detection.zip
   ```

Kod arşivi açmadan, yalnızca etiketli iki dosyayı (`train_transaction.csv`, `train_identity.csv`) okur.
Kaggle'ın test dosyalarında etiket olmadığı için bu dosyalar kullanılmaz. İlk çalıştırma CSV dosyalarını
okuyup `data/cache/` klasörüne sıkıştırılmış Parquet kopyaları yazar; sonraki çalıştırmalar bu kopyalardan
başlar. `data/` klasörünün içeriği `.gitignore` ile repodan dışlanmıştır.

## Analizin çalıştırılması

Bütün komutlar repo klasöründe, sanal ortam etkinken çalıştırılır. Her betik, çalıştırılınca ne
yaptığını ve hangi dosyaları yazdığını ekrana basar. Aşamalar ve rapordaki karşılıkları:

| Sıra | Komut | Ne yapar | Rapordaki yeri |
|---:|---|---|---|
| 1 | `python run_eda.py` | Keşifsel analiz, zaman sıralı bölme, eksiklik profili | 4.2 |
| 2 | `python run_domain_checks.py` | Ön işleme kararlarının gerekçesi olan dolandırıcılık oranları | 5.3.1 |
| 3 | `python run_baseline.py` | Ön işleme ve temel LightGBM modelinin ayarlanması (20 deneme) | 5.3.1, 6.2.6 |
| 4 | `python run_lgbm_variants.py` | Ön işleme varyantlarının doğrulama döneminde karşılaştırılması | 5.3.1, 6.2.2 |
| 5 | `python run_fcm_synthetic.py` | FCM'nin bilinen yanıtı olan yapay veride doğrulanması | 6.2.1 |
| 6 | `python run_fcm_selection.py` | FCM parametre seçimi (β, m, c), kararlılık, değişken sıralaması | 5.3.4, 6.2.3 |
| 7 | `python run_fcm_family.py` | Ürün ailesi bazında FCM | 5.3.5, 6.2.3 |
| 8 | `python run_shap_selection.py` | SHAP sıralaması ve FCM–SHAP örtüşmesi | 5.3.6, 6.2.4 |
| 9 | `python run_fcm_selection.py --no-patterns` | Eksiklik deseni göstergeleri olmadan karşılaştırma | 6.2.3 |
| 10 | `python run_select_k.py` | Seçilecek değişken sayısı k ve üyelik kümesi sayısı c | 5.3.7, 6.2.5 |
| 11 | `python run_models.py` | Karşılaştırılan beş modelin aynı bütçeyle ayarlanması | 5.3.7, 6.2.6 |
| 12 | `python run_test_evaluation.py` | **Test döneminin tek seferlik değerlendirmesi** (aşağıya bakın) | 5.3.8, 6.3 |
| 13 | `python run_adjusted_intervals.py` | Bonferroni düzeltmeli aralıklar (test dönemini yeniden okumaz) | 6.3.2 |
| 14 | `python run_ranking_overlap.py` | Bütün sıralamaların örtüşme tablosu | 6.2.4 |
| 15 | `python run_fuzzifier_bound_check.py` | m üst sınırının yaklaşık ve tam tanımla karşılaştırılması | 5.3.3 |
| 16 | `python run_family_shap.py` | Aile içi SHAP sıralamaları (kontrol analizi) | 6.2.7 |
| 17 | `python run_random_selection.py` | Rastgele değişken seçimi kontrolü | 6.2.7 |

Sıra önemlidir: sonraki aşamalar öncekilerin `outputs/` klasörüne yazdığı dosyaları okur. 15–17.
adımlar test değerlendirmesinden sonra kontrol amacıyla eklenmiştir; yalnızca eğitim ve doğrulama
dönemlerini kullanırlar. Yazarın bilgisayarında ölçülen süreler: `run_family_shap.py` yaklaşık 16 dakika,
`run_random_selection.py` yaklaşık 37 dakika, `run_fuzzifier_bound_check.py` yaklaşık 1 dakika. FCM
parametre taraması ve model ayarlama aşamaları birkaç saat sürebilir.

**Hızlı denetim.** Uzun aşamaların çoğu, hiçbir şey kaydetmeyen kısa bir denetim çalıştırmasını destekler:

```
python run_baseline.py --trials 2
python run_fcm_selection.py --quick
python run_fcm_family.py --quick
python run_shap_selection.py --quick
python run_select_k.py --quick
python run_models.py --models fcm --trials 2
python run_random_selection.py --quick
python run_family_shap.py --quick
```

**Ön işleme varyantlarının birebir tekrarı (4. adım).** Raporlanan varyant karşılaştırması, erken durma
sabrı 100 iken yapılmıştır; sabır daha sonra 500'e çıkarılmıştır (gerekçesi `config.py` içinde). Aynı
sayıları elde etmek için `config.py` içinde geçici olarak `EARLY_STOPPING_ROUNDS = 100` yapın, sonra:

```
python run_lgbm_variants.py
python run_lgbm_variants.py --append --variants "original filter + native" "+ native categorical" "+ both" --seeds 42 7 2026 11 123
```

İlk komut altı varyantı 42, 7 ve 2026 tohumlarıyla, ikincisi üç varyantı ek olarak 11 ve 123
tohumlarıyla çalıştırır. Ardından değeri yeniden 500 yapın.

**Diğer karşılaştırma.** Onaylı öneri formundaki medyanla doldurma yaklaşımı da tekrar edilebilir:
`python run_fcm_selection.py --missing median`. Bu çalıştırma bütün çıktı adlarına `_median` ekler.

## Test döneminin kilidi

Test dönemi (günler 142–182) hiçbir seçimde kullanılmamış, bütün kararlar kesinleştikten sonra bir kez
açılmıştır. Bunu güvenceye almak için iki kilit vardır:

1. `config.py` içindeki `EVALUATE_TEST` değeri `False` iken `run_test_evaluation.py` çalışmaz. Repo bu
   değerle gelir. Kendi tekrarınızda 11. adımdan sonra değeri `True` yapın.
2. Her test değerlendirmesi `outputs/models/test_evaluation_record.json` dosyasına zamanı ve modellerin
   özet değerleriyle kaydedilir. Kayıt varken ikinci bir değerlendirme ancak `--repeat` seçeneğiyle
   yapılabilir ve o da kayda geçer.

Repodaki kayıt, raporlanan tek değerlendirmeyi (12 Aralık 2026) gösterir. Analizi baştan bağımsız olarak
tekrarlıyorsanız bu kaydı silin; kendi tek seferlik değerlendirmeniz yeni bir kayıt oluşturur.

## Çıktılar

| Yol | İçerik |
|---|---|
| `outputs/tables/` | Raporda kullanılan bütün tablolar. Her dosyanın adı onu üreten betiği gösterir (örneğin `fcm_*.csv` → `run_fcm_selection.py`, `test_*.csv` → `run_test_evaluation.py`). |
| `outputs/figures/` | Şekiller; numaralar üretim sırasını izler. `*_table_*.png` dosyaları tabloların sunum için görselleridir. |
| `outputs/models/*.json` | Seçilen parametreler ve değişken listeleri, k ve c seçimleri (`selection_choices.json`), test kaydı. |
| `outputs/eda_summary.md` | Keşifsel analizin özeti. |

Betikler ayrıca `outputs/models/` altına model dosyalarını (`*_lightgbm.txt`, `*.pkl`) ve
`outputs/predictions/` altına işlem bazında tahminleri yazar. Bunlar veri içerdiği ya da veriden
türetildiği için repoya **eklenmez** (bkz. [Veri, etik ve gizlilik](#veri-etik-ve-gizlilik)).

## Yöntemle ilgili notlar

Ayrıntılar ve kaynaklar raporun 5. bölümündedir; aşağıdakiler kısa bir özettir.

- **Zaman sıralı bölme.** İşlemler `TransactionDT`'ye göre sıralanıp bütün günler korunarak yaklaşık
  %60 / %20 / %20 oranında eğitim (günler 1–101), doğrulama (102–141) ve test (142–182) dönemlerine
  ayrılır.
- **Sızıntının önlenmesi.** Model kararlarını etkileyen her istatistik (eksiklik oranları, kategori
  düzeyleri, standartlaştırma, FCM girdisi) yalnızca eğitim döneminden öğrenilir. `TransactionID` hiçbir
  modelde girdi olarak kullanılmaz.
- **Kategorik değişkenler.** Veri sağlayıcısının tanımına göre 49 değişken kategoriktir; 18'i sayısal
  kodlarla saklandığı için sayı gibi işlenmez.
- **Özellik ağırlıklı FCM.** Huang ve arkadaşlarının (2005) W-k-means ağırlıklandırması FCM'ye
  uyarlanmış, eksik değerler Hathaway ve Bezdek'in (2001) kısmi uzaklık stratejisiyle ele alınmıştır.
  Eksiklik desenleri, birleştirilmiş göstergelerle FCM girdisine katılır. Çok seyrek değişkenler FCM
  girdisinden çıkarılır, ama bütün LightGBM modellerinde kalır.
- **FCM parametreleri.** Her β için c ve m doğrulama örneğindeki Xie–Beni indeksine göre, β ise sıralama
  kararlılığına göre seçilir. m, Yu, Cheng ve Huang'ın (2004) üst sınırının altında tutulur. Seçilen
  ayar: β = 4, m = 1,1, c = 5.
- **k ve c seçimi.** Doğrulama döneminde, en iyi AP'ye 0,002'den yakın olan en küçük değer seçilir
  (0,002, tohumlar arası standart sapmadır). Seçimler: SHAP k = 200, global FCM k = 300, aile bazlı FCM
  k = 300, üyelik c = 2.
- **Değerlendirme.** Her model aynı rastgele arama uzayı, deneme sayısı ve tohumla ayarlanır. Erken durma
  ve model seçimi doğrulama AP'sine göre yapılır. Test belirsizliği gün bloğu önyüklemesi (1.000 tekrar)
  ve dokuz karşılaştırma için Bonferroni düzeltmesiyle raporlanır.

## Tekrarlanabilirlik

- Rastgele tohum `config.RANDOM_SEED = 42`'dir. LightGBM deterministik modda ve satır bazlı histogramla
  çalışır (`src/modeling.py`), bu nedenle aynı makinede aynı komutlar aynı sayıları üretir.
- Farklı bir işletim sistemi, işlemci ya da kütüphane sürümüyle küçük sayısal farklar oluşabilir. Rapordaki
  sayılar Windows, Python 3.11.9 ve `requirements-lock.txt` sürümleriyle üretilmiştir.
- Raporlanan sonuçların tamamı `outputs/tables/` ve `outputs/figures/` klasörlerindedir; analizi yeniden
  çalıştırmadan incelenebilir.

## Veri, etik ve gizlilik

- Veri, Kaggle yarışma kurallarının 7. bölümü uyarınca yalnızca ticari olmayan akademik amaçla
  kullanılmıştır (Vesta Corporation, IEEE-CIS Fraud Detection, 2019). Ham veri, işlem bazında tahminler,
  model dosyaları ve FCM nesneleri bu repoda yer almaz; `.gitignore` bunları dışlar.
- Repodaki tablolar yalnızca toplu istatistikler içerir (oranlar, sayımlar, değişken ağırlıkları,
  ölçütler); tek bir işleme ait hiçbir satır yoktur.
- Değişkenleri birleştirerek kart sahiplerini ya da kartları tanımlamaya yönelik hiçbir işlem
  yapılmamıştır. Yarışmanın kazanan çözümlerinin kullandığı türetilmiş müşteri kimliği bu projede
  bilinçli olarak dışarıda bırakılmıştır.
- Raporun yazımında üretken yapay zekâ desteği alınmıştır; kapsamı raporun önsözünde ve 5.1. bölümünde
  açıklanmıştır.

**Bu repoya katkıda bulunacaklar için:** `data/` ve `outputs/predictions/` klasörlerindeki dosyaları,
`outputs/models/` altındaki `.txt` ve `.pkl` dosyalarını hiçbir koşulda commit etmeyin. Commit'ten önce
`git status` ile eklenecek dosyaları kontrol edin.

## Lisans

Kod [MIT lisansı](LICENSE) ile paylaşılmıştır. Lisans yalnızca bu repodaki kodu kapsar. IEEE-CIS veri
seti Kaggle yarışma kurallarına tabidir ve bu lisansla dağıtılmaz.
