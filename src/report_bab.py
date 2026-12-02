"""Konten laporan: BAB I-V dan Daftar Pustaka (LAPORAN.md bagian 6, 9, 10).

Seluruh angka dikutip dari hasil eksperimen aktual:
    reports/data_validation.md   -> inspeksi dataset
    reports/model_comparison.md  -> tabel 20 konfigurasi
    models/results.csv           -> metrik per konfigurasi
    models/train_metadata.json   -> konfigurasi split & vectorizer
    src.report_numbers           -> EDA, split, contoh kesalahan klasifikasi

Tidak ada materi web application (keputusan pemilik laporan).
"""
from __future__ import annotations

from docx.shared import Inches

from .build_report import bullets, gambar, h1, h2, h3, numbered, para, tabel


# ===========================================================================
# BAB I PENDAHULUAN
# ===========================================================================
def bab1(doc) -> None:
    h1(doc, "BAB I PENDAHULUAN")

    h2(doc, "1.1 Latar Belakang")
    para(doc,
         "Media sosial telah menjadi bagian tak terpisahkan dari kehidupan "
         "masyarakat modern. Twitter (X) sebagai salah satu platform "
         "komunikasi microblogging paling populer memberi ruang bagi jutaan "
         "pengguna untuk berbagi pendapat, berita, dan ekspresi harian "
         "secara terbuka. Namun, keterbukaan tersebut membawa konsekuensi "
         "berupa maraknya ujaran kebencian (hate speech) yang menyerang "
         "individu maupun kelompok berdasarkan ras, jenis kelamin, agama, "
         "atau pandangan politik. Jurnal Naik et al. (2024) menegaskan bahwa "
         "hate speech tidak hanya merusak lingkungan percakapan daring "
         "melainkan juga berpotensi menimbulkan konsekuensi serius bagi "
         "masyarakat secara keseluruhan.")
    para(doc,
         "Moderasi konten secara manual tidak lagi memadai mengingat volume "
         "tweet yang sangat besar dan terus bertambah. Natural Language "
         "Processing (NLP) menawarkan solusi dengan mengotomatiskan "
         "pemahaman teks, sementara Machine Learning (ML) menyediakan "
         "algoritma klasifikasi yang dapat dilatih untuk mengenali pola "
         "ujaran kebencian dari contoh berlabel. Dengan demikian, klasifikasi "
         "teks menjadi tugas klasik yang relevan: mengubah teks mentah "
         "menjadi representasi numerik, melatih model, lalu mengevaluasi "
         "kemampuannya mengenali kelas yang dituju.")
    para(doc,
         "Tantangan utama pada klasifikasi hate speech adalah "
         "ketidakseimbangan kelas (imbalanced data). Pada dataset yang "
         "digunakan dalam implementasi ini, kelas non-hate speech "
         "mendominasi dengan 27.434 data (93,25%) berbanding 1.986 data "
         "hate speech (6,75%) — rasio sekitar 13,8 : 1. Ketidakseimbangan "
         "ini membuat model cenderung condong ke kelas mayoritas: accuracy "
         "terlihat tinggi, tetapi tweet berlabel hate speech justru banyak "
         "yang terlewat. Karena itu penanganan imbalanced data menjadi "
         "fokus utama eksperimen ini.")
    para(doc,
         "Implementasi ini disusun berdasarkan jurnal Social Media "
         "Sentiment Analysis Using Twitter Dataset (Naik et al., 2024) yang "
         "menggunakan dataset Twitter Hate Speech dari Kaggle, preprocessing "
         "teks, Bag of Words, serta empat algoritma Machine Learning: Random "
         "Forest, Logistic Regression, Decision Tree, dan Support Vector "
         "Classifier. Metodologi jurnal direproduksi sejalan dengan "
         "kondisi dataset aktual, kemudian diperkaya dengan eksperimen "
         "penanganan imbalanced data (class weighting, undersampling, "
         "oversampling, dan SMOTE) yang tidak dibahas tuntas dalam jurnal. "
         "Seluruh hasil yang dilaporkan dalam dokumen ini berasal dari "
         "eksperimen yang benar-benar dijalankan, bukan angka kutipan dari "
         "jurnal.")
    para(doc,
         "Perlu ditegaskan bahwa meskipun jurnal referensi menggunakan "
         "istilah sentiment analysis dan mendeskripsikan label sebagai "
         "positif/negatif, dataset yang digunakan pada kenyataannya adalah "
         "klasifikasi hate speech. Berdasarkan telaah terhadap sumber "
         "dataset dan inspeksi contoh tweet aktual, label 0 berarti "
         "non-hate speech (tweet normal) dan label 1 berarti hate "
         "speech/offensive (tweet mengandung unsur rasis, seksis, atau "
         "serangan personal). Oleh karena itu, laporan ini secara konsisten "
         "menggunakan istilah **hate speech classification**.")

    h2(doc, "1.2 Rumusan Masalah")
    para(doc, "Berdasarkan uraian di atas, rumusan masalah dalam implementasi ini adalah:")
    numbered(doc, [
        "Bagaimana melakukan preprocessing terhadap data tweet agar "
        "bersih dan representatif untuk klasifikasi?",
        "Bagaimana mengubah teks tweet menjadi fitur numerik menggunakan "
        "Bag of Words?",
        "Bagaimana mengatasi ketidakseimbangan kelas pada dataset yang "
        "bersifat imbalanced (13,8 : 1)?",
        "Bagaimana performa Random Forest, Logistic Regression, Decision "
        "Tree, dan SVC dalam klasifikasi hate speech pada dataset ini?",
        "Bagaimana pengaruh penanganan imbalanced data terhadap performa "
        "keempat model tersebut?",
    ])

    h2(doc, "1.3 Tujuan")
    para(doc, "Tujuan yang ingin dicapai dari implementasi ini adalah:")
    numbered(doc, [
        "Melakukan preprocessing data tweet (case folding, cleaning, "
        "tokenisasi, stopword removal, dan stemming) sehingga menghasilkan "
        "teks bersih yang siap dijadikan fitur.",
        "Mengubah teks tweet menjadi representasi numerik menggunakan Bag "
        "of Words (CountVectorizer) dan mencatat karakteristik "
        "vocabulary serta dimensi matriks fitur.",
        "Menganalisis ketidakseimbangan kelas dan menerapkan metode "
        "penanganan imbalanced data (class weighting, undersampling, "
        "oversampling, dan SMOTE) secara tepat agar tidak terjadi data "
        "leakage.",
        "Melatih dan mengevaluasi empat algoritma Machine Learning — Random "
        "Forest, Logistic Regression, Decision Tree, dan SVC — menggunakan "
        "accuracy, precision, recall, F1-score, macro F1, dan confusion "
        "matrix.",
        "Mengukur pengaruh penanganan imbalanced data terhadap performa "
        "model dan membandingkan hasil implementasi dengan jurnal "
        "referensi.",
    ])

    h2(doc, "1.4 Manfaat")
    para(doc, "Manfaat yang diharapkan dari implementasi ini adalah:")
    bullets(doc, [
        "**Akademis** — menambah khazanah kajian penerapan Machine "
        "Learning pada klasifikasi teks media sosial berbahasa Inggris "
        "dengan dataset publik yang dapat direproduksi.",
        "**Pembelajaran Machine Learning** — memberikan pengalaman "
        "langsung menjalankan siklus penuh: inspeksi data, EDA, "
        "preprocessing, feature extraction, training, dan evaluasi dengan "
        "empat algoritma klasik.",
        "**Natural Language Processing** — memperdalam pemahaman tentang "
        "pipeline NLP untuk teks media sosial yang penuh noise (mention, "
        "hashtag, emoji, slang, dan singkatan).",
        "**Klasifikasi teks** — mendokumentasikan perbandingan objektif "
        "antarmodel melalui metrik yang sesuai untuk data berkelas "
        "tidak seimbang.",
        "**Penanganan imbalanced data** — menyajikan bukti empiris bagaimana "
        "masing-masing metode memengaruhi recall kelas minoritas sehingga "
        "dapat menjadi rujukan penelitian lanjutan.",
    ])

    h2(doc, "1.5 Batasan Masalah")
    para(doc, "Agar fokus implementasi tetap terjaga, laporan ini dibatasi sebagai berikut:")
    numbered(doc, [
        "Dataset adalah Twitter Hate Speech dari Kaggle (file training dan "
        "testing) dengan label 0 = non-hate speech dan 1 = hate speech.",
        "Tugas yang dikerjakan adalah klasifikasi hate speech dua kelas, "
        "bukan analisis sentimen positif/negatif secara umum.",
        "Preprocessing dibatasi pada tahap case folding, cleaning, "
        "tokenisasi, stopword removal (kata negasi dipertahankan), dan "
        "stemming.",
        "Feature extraction hanya menggunakan Bag of Words (CountVectorizer) "
        "sesuai metodologi jurnal; metode lain seperti TF-IDF atau Word2Vec "
        "berada di luar cakupan.",
        "Algoritma yang dievaluasi tepat empat: Random Forest, Logistic "
        "Regression, Decision Tree, dan Support Vector Classifier.",
        "Penanganan imbalanced data dibatasi pada metode yang benar-benar "
        "dieksperimenkan: class weighting, random undersampling, random "
        "oversampling, dan SMOTE — semuanya hanya pada data training.",
        "Evaluasi menggunakan data validasi internal bertabel label "
        "(stratified 80:20). Dataset test Kaggle tanpa label tidak dipakai "
        "untuk menghitung metrik evaluasi.",
        "Pengembangan aplikasi web/penerapan sistem tidak dibahas dalam "
        "laporan ini.",
    ])


# ===========================================================================
# BAB II LANDASAN TEORI
# ===========================================================================
def bab2(doc) -> None:
    h1(doc, "BAB II LANDASAN TEORI")

    # ---------------------------------------------------------------- 2.1
    h2(doc, "2.1 Natural Language Processing")
    para(doc,
         "Natural Language Processing (NLP) adalah cabang kecerdasan buatan "
         "yang berfokus pada interaksi antara komputer dan bahasa manusia. "
         "NLP menggabungkan teknik linguistik komputasional dan Machine "
         "Learning untuk memahami, menganalisis, serta menghasilkan teks "
         "dalam bahasa alami (Bird, Klein, & Loper, 2009).")
    para(doc,
         "Dalam konteks klasifikasi teks, NLP menyediakan pipeline baku: "
         "pra-pemrosesan teks (penghapusan noise dan normalisasi), "
         "tokenisasi menjadi unit kata, penguraian teks menjadi representasi "
         "numerik melalui feature extraction, hingga penerapan algoritma "
         "klasifikasi untuk memprediksi label. Tweet merupakan teks pendek "
         "dengan karakteristik khas seperti mention (@user), hashtag, "
         "singkatan, dan slang sehingga tahap pra-pemrosesan memegang peran "
         "penting sebelum teks masuk ke model (Naik et al., 2024).")
    para(doc,
         "Implementasi ini menerapkan NLP pada dua tahap utama, yaitu "
         "preprocessing teks dan feature extraction dengan Bag of Words, "
         "sehingga tweet mentah dapat dikonversi menjadi matriks fitur "
         "numerik yang dapat diproses algoritma Machine Learning.")

    # ---------------------------------------------------------------- 2.2
    h2(doc, "2.2 Hate Speech Classification")
    para(doc,
         "Hate speech adalah ujaran yang menyerang atau merendahkan "
         "individu maupun kelompok berdasarkan atribut tertentu seperti ras, "
         "jenis kelamin, agama, atau orientasi politik. Dalam dataset yang "
         "digunakan, kelas hate speech mencakup tweet dengan unsur rasis "
         "(racist), seksis (sexist), atau serangan personal (offensive).")
    para(doc,
         "Tujuan klasifikasi hate speech adalah mengenali secara otomatis "
         "tweet mana yang mengandung unsur kebencian sehingga dapat "
         "ditandai, difilter, atau dianalisis lebih lanjut. Perlu "
         "ditegaskan perbedaan mendasar antara **hate speech "
         "classification** dan **sentiment analysis**: sentiment analysis "
         "mengklasifikasikan polaritas perasaan (positif, negatif, netral) "
         "terhadap suatu objek, sedangkan hate speech classification "
         "menentukan apakah sebuah teks mengandung ujaran kebencian. Tweet "
         "berlabel negatif (misalnya keluhan terhadap layanan) tidak "
         "otomatis merupakan hate speech, dan sebaliknya sebuah tweet dapat "
         "menyampaikan sentimen positif terhadap kelompok tertentu namun "
         "tetap bersifat menyerang kelompok lain.")
    para(doc,
         "Meskipun jurnal referensi menyebut label 0 sebagai positive dan 1 "
         "sebagai negative, pemetaan label pada dataset ini diverifikasi "
         "melalui dokumentasi sumber dataset serta inspeksi contoh tweet "
         "aktual. Konsisten dengan hasil verifikasi tersebut, definisi label "
         "yang dipakai sepanjang laporan ini adalah:")
    tabel(doc,
          "Definisi label dataset",
          ["Label", "Kategori", "Deskripsi"],
          [
              ["0", "Non-Hate", "Tweet normal tanpa unsur kebencian"],
              ["1", "Hate/Offensive",
               "Tweet mengandung unsur rasis, seksis, atau serangan personal"],
          ],
          lebar_kolom=[0.7, 1.5, 4.2], rata_tengah=True)

    # ---------------------------------------------------------------- 2.3
    h2(doc, "2.3 Machine Learning")
    para(doc,
         "Machine Learning adalah pendekatan yang memungkinkan sistem belajar "
         "dari data untuk meningkatkan kemampuannya tanpa diprogram secara "
         "eksplisit. Dalam implementasi ini digunakan **supervised learning**, "
         "yaitu model dilatih pada data yang sudah memiliki label benar "
         "(0 atau 1) sehingga model dapat mempelajari hubungan antara fitur "
         "tweet dan kelasnya.")
    para(doc,
         "Klasifikasi adalah bentuk supervised learning yang tujuannya "
         "memetakan input ke dalam kelas diskrit. Pada kasus klasifikasi "
         "dua kelas, model mempelajari batas keputusan (decision boundary) "
         "dari data latih, lalu menggunakan batas tersebut untuk memprediksi "
         "kelas data baru yang belum pernah dilihat.")
    para(doc,
         "Data dibagi menjadi **training set** untuk mengoptimalkan "
         "parameter model dan **validation set** untuk mengukur kemampuan "
         "model pada data yang tidak dipakai saat pelatihan. Validasi "
         "membantu mendeteksi overfitting — kondisi di mana model terlalu "
         "hafal pada data latih sehingga performanya buruk pada data baru. "
         "Pembagian dilakukan secara stratified agar proporsi kelas pada "
         "kedua subset tetap sebanding dengan distribusi asli, penting "
         "mengingat kondisi dataset yang imbalanced.")

    # ---------------------------------------------------------------- 2.4
    h2(doc, "2.4 Text Preprocessing")
    para(doc,
         "Text preprocessing adalah tahap penyiapan teks mentah agar "
         "konsisten dan bebas noise sebelum dijadikan fitur. Tahapan yang "
         "digunakan dalam implementasi ini adalah:")
    bullets(doc, [
        "**Cleaning** — penghapusan komponen yang tidak memberi informasi "
        "klasifikasi: URL, mention (@user), karakter non-huruf (emoji, "
        "angka, tanda baca), serta normalisasi spasi. Tanda hashtag (#) "
        "dihapus sedangkan kata setelahnya tetap dipertahankan karena kerap "
        "mengandung makna.",
        "**Tokenization** — pemecahan teks menjadi unit kata (token) "
        "menggunakan word_tokenize dari NLTK (Bird et al., 2009).",
        "**Stopword removal** — penghapusan kata umum berfrekuensi tinggi "
        "yang minim informasi (the, is, at, dst.). Pengecualian penting: "
        "kata negasi (not, no, never, don't, isn't, dst.) dipertahankan "
        "karena dapat membalik makna sebuah kalimat.",
        "**Stemming** — pemenggalan imbuhan ke bentuk dasar menggunakan "
        "Porter Stemmer untuk bahasa Inggris (Porter, 1980), misalnya "
        "happier -> happi dan running -> run, sehingga variasi bentuk kata "
        "menjadi satu representasi.",
    ])
    para(doc,
         "Pemilihan tahapan ini mengikuti metodologi jurnal referensi "
         "sekaligus mempertimbangkan karakteristik teks media sosial yang "
         "penuh noise. Kata negasi sengaja tidak dihapus agar konteks "
         "sentimen dan ujaran kebencian tidak terdistorsi.")

    # ---------------------------------------------------------------- 2.5
    h2(doc, "2.5 Bag of Words")
    para(doc,
         "Bag of Words (BoW) adalah teknik feature extraction yang merepresentasikan "
         "dokumen sebagai himpunan (multiset) kata tanpa memperhatikan urutan "
         "dan tata bahasa. Setiap dokumen dipetakan menjadi vektor berisi "
         "jumlah kemunculan (term frequency) tiap kata pada vocabulary.")
    para(doc,
         "Vocabulary dibangun dari seluruh kata unik pada data training. "
         "Dalam implementasi ini, CountVectorizer dari scikit-learn "
         "digunakan dengan batas maksimal 10.000 fitur dan min_df = 2 "
         "(kata yang muncul pada kurang dari 2 dokumen diabaikan) sehingga "
         "vocabulary terjaga pada ukuran yang terukur. Setiap kata memiliki "
         "indeks tetap pada vektor; dokumen hanya memiliki nilai non-nol "
         "pada posisi kata yang terkandung di dalamnya.")
    para(doc,
         "Kelebihan BoW antara lain sederhana, cepat dihitung, mudah "
         "diinterpretasikan, dan terbukti efektif untuk klasifikasi teks "
         "pendek seperti tweet. Keterbatasannya adalah kehilangan informasi "
         "urutan dan konteks, menghasilkan matriks berdimensi sangat tinggi "
         "yang sebagian besar bernilai nol (sparse), serta tidak menangani "
         "kata tak dikenal di luar vocabulary. Dalam eksperimen ini BoW "
         "menjadi satu-satunya representasi fitur agar seluruh algoritma dan "
         "metode penanganan imbalance dibandingkan pada kondisi yang setara "
         "— sejalan dengan metodologi jurnal referensi.")

    # ---------------------------------------------------------------- 2.6
    h2(doc, "2.6 Imbalanced Data")
    para(doc,
         "Imbalanced data adalah kondisi di mana distribusi kelas pada "
         "dataset tidak seimbang. Kelas dengan jumlah terbanyak disebut "
         "**majority class**, sedangkan kelas dengan jumlah paling sedikit "
         "disebut **minority class**. Pada dataset implementasi ini:")
    bullets(doc, [
        "Kelas 0 (Non-Hate) — majority class: **27.434 data (93,25%)**.",
        "Kelas 1 (Hate/Offensive) — minority class: **1.986 data (6,75%)**.",
        "Rasio ketidakseimbangan ≈ **13,8 : 1**.",
    ])
    para(doc,
         "Penyebab umum ketidakseimbangan kelas antara lain perbedaan "
         "kelangkaan peristiwa dalam dunia nyata (ujaran kebencian memang "
         "lebih jarang daripada percakapan normal), proses pengumpulan data "
         "yang tidak proporsional, serta sifat subjektif labeling hate "
         "speech yang membuat anotator cenderung menandai lebih sedikit "
         "tweet sebagai kelas positif.")
    para(doc,
         "Dampak terhadap model sangat nyata. Jika dataset didominasi kelas "
         "mayoritas, model dapat memperoleh accuracy tinggi hanya dengan "
         "memprediksi semuanya sebagai kelas mayoritas — accuracy terlihat "
         "bagus padahal kelas minoritas sama sekali tidak terdeteksi. "
         "Fenomena ini dikenal sebagai accuracy paradox. Sebagai ilustrasi "
         "pada dataset ini: model yang selalu memprediksi kelas 0 akan "
         "mendapatkan accuracy 93,25% tanpa mengenali satu pun tweet hate "
         "speech (recall kelas 1 = 0). Model yang bias ke kelas mayoritas "
         "seperti ini jelas tidak berguna untuk tujuan moderasi konten, "
         "karena justru hate speech yang paling perlu ditangkap menjadi "
         "lolos (false negative).")
    para(doc,
         "Karena itu, pada data imbalanced metrik accuracy tidak boleh "
         "menjadi satu-satunya dasar penilaian; recall, precision, dan "
         "F1-score pada kelas minoritas harus ikut dievaluasi (He & Garcia, "
         "2009).")

    # ---------------------------------------------------------------- 2.7
    h2(doc, "2.7 Metode Penanganan Imbalanced Data")
    para(doc,
         "Terdapat beragam strategi untuk mengatasi ketidakseimbangan kelas. "
         "Empat metode berikut benar-benar dieksperimenkan dalam implementasi "
         "ini, semuanya hanya diterapkan pada data training:")
    h3(doc, "a. Class Weighting")
    para(doc,
         "Class weighting tidak mengubah data, melainkan memberi bobot "
         "lebih besar pada kesalahan prediksi kelas minoritas selama proses "
         "training. Dengan pengaturan class_weight = 'balanced' pada "
         "scikit-learn, bobot tiap kelas dihitung sebagai n_samples / "
         "(n_classes × jumlah sampel kelas) sehingga kelas yang lebih "
         "sedikit mendapat bobot lebih besar. Pada training set dengan "
         "21.947 data kelas 0 dan 1.589 data kelas 1, bobot yang dihasilkan "
         "adalah 0,5362 untuk kelas 0 dan 7,4060 untuk kelas 1 — kelas "
         "minoritas diberi bobot sekitar 13,8 kali lipat. Kelebihannya: "
         "tidak ada data yang dibuang atau diduplikasi sehingga tidak ada "
         "risiko kehilangan informasi; kekurangannya: hasilnya bergantung "
         "pada algoritma yang mendukung pembobotan dan tidak menambah "
         "variasi contoh baru bagi kelas minoritas.")
    h3(doc, "b. Random Undersampling")
    para(doc,
         "Random undersampling mengurangi sebagian sampel kelas mayoritas "
         "secara acak hingga distribusi kelas menjadi seimbang. Kelebihannya: "
         "training menjadi lebih cepat dan kelas seimbang sempurna; "
         "kekurangannya: banyak informasi dari kelas mayoritas terbuang "
         "sehingga model berpotensi kehilangan pola yang berguna dan "
         "performa dapat menurun drastis.")
    h3(doc, "c. Random Oversampling")
    para(doc,
         "Random oversampling menduplikasi sampel kelas minoritas secara "
         "acak hingga jumlahnya menyamai kelas mayoritas. Kelebihannya: "
         "tidak ada data yang hilang dan implementasi sederhana; "
         "kekurangannya: duplikasi berulang dapat menyebabkan model "
         "menghafal contoh minoritas (overfitting) tanpa menambah keragaman "
         "contoh baru.")
    h3(doc, "d. SMOTE")
    para(doc,
         "SMOTE (Synthetic Minority Over-sampling Technique) menghasilkan "
         "contoh sintetis baru bagi kelas minoritas dengan menginterpolasi "
         "antara sebuah contoh minoritas dan tetangga terdekatnya (Chawla et "
         "al., 2002). Kelebihannya: menambah keragaman contoh minoritas "
         "alih-alih sekadar menduplikasi. Kekurangannya: asumsi jarak "
         "antar-tetangga kurang representatif pada representasi sparse "
         "berdimensi tinggi seperti Bag of Words, sehingga hasilnya tidak "
         "selalu lebih baik daripada oversampling acak.")
    para(doc,
         "**Risiko data leakage.** Resampling yang dilakukan sebelum "
         "pembagian train/validation akan bocor ke data validasi sehingga "
         "metrik evaluasi terlalu optimis. Pada implementasi ini, pembagian "
         "stratified dilakukan lebih dulu, baru resampling dijalankan "
         "seclusively pada data training internal; validation set selalu "
         "memakai distribusi asli. Aturan ini berlaku untuk seluruh "
         "eksperimen agar perbandingan hasil tetap adil (He & Garcia, "
         "2009).")

    # ---------------------------------------------------------------- 2.8
    h2(doc, "2.8 Algoritma Machine Learning")
    para(doc,
         "Empat algoritma berikut digunakan sesuai metodologi jurnal "
         "referensi. Masing-masing dipilih karena merupakan algoritma "
         "klasik yang umum dipakai pada klasifikasi teks dan memiliki "
         "karakter komputasi yang dapat ditangani perangkat yang tersedia.")
    h3(doc, "a. Random Forest")
    para(doc,
         "Random Forest adalah metode ensemble yang menggabungkan ratusan "
         "pohon keputusan (decision tree) yang dilatih pada subset data dan "
         "fitur secara acak; prediksi akhir ditentukan melalui voting mayoritas "
         "dari seluruh pohon (Breiman, 2001). Kelebihannya: tahan terhadap "
         "overfitting dibanding satu pohon tunggal, mampu menangani fitur "
         "berdimensi tinggi, dan memberikan skor feature importance. "
         "Kekurangannya: lebih lambat dilatih dibanding model linear dan "
         "kurang interpretable. Pada klasifikasi teks, Random Forest efektif "
         "karena dapat menangkap interaksi antarkata yang kompleks meskipun "
         "representasinya sparse.")
    h3(doc, "b. Logistic Regression")
    para(doc,
         "Logistic Regression adalah algoritma klasifikasi linear yang "
         "memodelkan probabilitas suatu sampel termasuk dalam kelas melalui "
         "fungsi logistik terhadap kombinator linier fitur, lalu mengambil "
         "kelas dengan probabilitas tertinggi. Kelebihannya: cepat, "
         "ringan, stabil pada fitur berdimensi tinggi, dan bobot fiturnya "
         "dapat dibaca sebagai kontribusi terhadap kelas. Kekurangannya: "
         "hanya menangkap hubungan linear antarkata sehingga performa "
         "menurun bila pola klasifikasi sangat kompleks. Efisiensinya "
         "menjadikannya baseline yang baik pada teks sparse seperti Bag of "
         "Words.")
    h3(doc, "c. Decision Tree")
    para(doc,
         "Decision Tree membangun struktur percabangan if-then dari fitur "
         "data; setiap simpul memilih fitur dan ambang yang paling baik "
         "memisahkan kelas, dan daun pohon menjadi keputusan akhir. "
         "Kelebihannya: sangat mudah dipahami dan divisualisasikan serta "
         "tidak memerlukan normalisasi data. Kekurangannya: cenderung "
         "overfitting pada data training dan performanya paling tidak "
         "stabil di antara keempat model. Nilainya di sini sebagai "
         "perbandingan seberapa jauh model sederhana mampu bersaing.")
    h3(doc, "d. Support Vector Classifier (SVC)")
    para(doc,
         "SVC bekerja dengan menemukan hyperplane terbaik yang memisahkan "
         "kelas dengan margin maksimal di ruang fitur berdimensi tinggi "
         "(Cortes & Vapnik, 1995). Kernel trick memungkinkan SVC menangani "
         "hubungan non-linear. Kelebihannya: kuat pada data berdimensi "
         "tinggi dan efektif pada klasifikasi teks. Kekurangannya: biaya "
         "training tinggi pada data besar dan tidak berskala untuk matriks "
         "kernel berukuran sangat besar. Dalam implementasi ini digunakan "
         "kernel linear karena matriks Bag of Words sparse berukuran "
         "sekitar 23.536 × 9.563 membuat perhitungan kernel non-linear "
         "(RBF) tidak realistis dari sisi memori; kernel linear adalah "
         "praktik standar SVM untuk teks.")

    # ---------------------------------------------------------------- 2.9
    h2(doc, "2.9 Metrik Evaluasi")
    para(doc,
         "Evaluasi model menggunakan lima metrik utama plus confusion "
         "matrix, sebagaimana disyaratkan untuk analisis klasifikasi dengan "
         "kelas tidak seimbang:")
    bullets(doc, [
        "**Accuracy** — proporsi prediksi benar terhadap seluruh data. "
        "Mudah dipahami tetapi menyesatkan pada data imbalanced karena "
        "didominasi kelas mayoritas.",
        "**Precision (kelas 1)** — dari seluruh tweet yang diprediksi hate "
        "speech, berapa persen yang benar-benar hate speech. Precision "
        "tinggi berarti sedikit non-hate speech yang dituduh keliru "
        "(false positive sedikit).",
        "**Recall (kelas 1)** — dari seluruh tweet hate speech, berapa "
        "persen yang berhasil ditangkap model. Recall tinggi berarti sedikit "
        "hate speech yang lolos (false negative sedikit); pada moderasi "
        "konten, recall kelas minoritas adalah perhatian utama.",
        "**F1-score (kelas 1)** — rata-rata harmonik antara precision dan "
        "recall; tinggi hanya bila keduanya sama-sama baik.",
        "**Macro F1** — rata-rata F1-score kedua kelas tanpa memperhitungkan "
        "jumlah sampel, sehingga kelas minoritas berbobot sama dengan "
        "mayoritas. Inilah metrik utama pemilihan model dalam eksperimen ini.",
        "**Confusion matrix** — matriks 2 × 2 yang menampilkan jumlah True "
        "Negative, False Positive, False Negative, dan True Positive sehingga "
        "kesalahan klasifikasi per kelas terlihat eksplisit.",
    ])
    para(doc,
         "Dengan peta label 0 = non-hate dan 1 = hate speech, maknanya: "
         "TN = tweet normal diprediksi normal, FP = tweet normal keliru "
         "dituduh hate speech, FN = hate speech lolos tak terdeteksi, dan "
         "TP = hate speech berhasil ditangkap. Nilai FN dan recall kelas 1 "
         "menjadi fokus analisis karena berkaitan langsung dengan "
         "keberhasilan deteksi hate speech.")


# ===========================================================================
# BAB III METODOLOGI IMPLEMENTASI
# ===========================================================================
def bab3(doc) -> None:
    h1(doc, "BAB III METODOLOGI IMPLEMENTASI")

    # ---------------------------------------------------------------- 3.1
    h2(doc, "3.1 Sumber Dataset")
    para(doc,
         "Dataset yang digunakan adalah **Twitter Hate Speech** yang tersedia "
         "secara publik di Kaggle (https://www.kaggle.com/datasets/"
         "vkrahul/twitter-hate-speech). Dataset ini terdiri atas dua file "
         "utama: file training yang berisi label kelas, dan file testing "
         "yang hanya berisi teks tweet tanpa label. Karakteristik kedua "
         "file tersebut dirangkum pada Tabel 2.")
    tabel(doc,
          "Struktur dataset Twitter Hate Speech",
          ["File", "Kolom", "Jumlah Baris", "Keterangan"],
          [
              ["train_tweet.csv", "id, label, tweet", "31.950",
               "Bertanda label (0/1); pemisah ';' + ~34 kolom artefak "
               "Excel yang dibuang saat pemuatan"],
              ["testing_tweet.csv", "id, tweet", "17.197",
               "Tanpa kolom label — hanya dipakai untuk prediksi, bukan "
               "perhitungan metrik evaluasi"],
          ],
          lebar_kolom=[1.4, 1.4, 1.0, 2.7])
    para(doc,
         "Perlu dicatat bahwa file training yang tersedia berisi 31.950 "
         "baris fisik, sedangkan jurnal referensi melaporkan 31.962 baris. "
         "Selisih 12 baris (semuanya kelas 0) hilang permanen akibat file "
         "pernah disimpan ulang melalui Excel sehingga tidak dapat "
         "dipulihkan. Seluruh analisis dalam laporan ini menggunakan data "
         "aktual yang tersedia dan dilaporkan apa adanya.")
    para(doc,
         "Karena file testing tidak memiliki kolom label, dataset tersebut "
         "tidak dapat digunakan untuk menghitung accuracy, precision, "
         "recall, F1-score, maupun confusion matrix. Seluruh metrik "
         "evaluasi dalam laporan ini dihitung dari data validasi internal "
         "hasil pembagian data training (lihat bagian 3.7).")

    # ---------------------------------------------------------------- 3.2
    h2(doc, "3.2 Alur Implementasi")
    para(doc,
         "Implementasi dijalankan mengikuti alur kerja yang konsisten dari "
         "data mentah hingga kesimpulan, sebagaimana ditampilkan pada "
         "Gambar 1. Alur ini memastikan setiap tahap dapat direproduksi "
         "dari file proyek yang tersimpan.")
    gambar(doc, "implementation_flow.png",
           "Diagram alur implementasi", lebar=5.2)
    para(doc,
         "Urutan kerjanya: dataset dibaca dan divalidasi (data inspection), "
         "kemudian dianalisis melalui exploratory data analysis untuk "
         "memahami distribusi dan karakteristik teks. Selanjutnya teks "
         "dibersihkan melalui preprocessing, dibagi menjadi data training "
         "dan validasi secara stratified, lalu diubah menjadi fitur numerik "
         "dengan Bag of Words. Pada data training internal dijalankan lima "
         "konfigurasi penanganan imbalanced data, masing-masing dilatih "
         "dengan empat algoritma, sehingga menghasilkan 20 konfigurasi "
         "eksperimen yang seluruhnya dievaluasi pada data validasi. Hasil "
         "akhirnya dibandingkan dengan jurnal referensi untuk menarik "
         "kesimpulan.")

    # ---------------------------------------------------------------- 3.3
    h2(doc, "3.3 Data Inspection")
    para(doc,
         "Data inspection bertujuan memastikan kualitas data sebelum "
         "eksperimen dijalankan. Pemeriksaan yang dilakukan meliputi: "
         "struktur file dan pemisah kolom, keberadaan missing values, "
         "kevalidan nilai label, duplikasi konten tweet, serta distribusi "
         "kelas. Temuan seluruh pemeriksaan dirangkum pada Tabel 3.")
    tabel(doc,
          "Hasil pembersihan data training",
          ["Pemeriksaan", "Jumlah", "Keterangan"],
          [
              ["Baris awal", "31.950", "Hasil pembacaan file"],
              ["Missing values (id, label)", "0", "Tidak ada nilai hilang"],
              ["Label tidak valid", "0", "Semua label berupa angka 0/1"],
              ["Tweet kosong", "1", "Dibuang"],
              ["Konten duplikat bertentangan label", "4 konten (27 baris)",
               "Label ambigu — seluruh baris dibuang"],
              ["Konten duplikat (label sama)", "2.502 baris",
               "Dipertahankan baris pertama"],
              ["**Baris final**", "**29.420**", "Digunakan untuk eksperimen"],
          ],
          lebar_kolom=[2.5, 1.4, 2.6])
    para(doc,
         "Selain itu, emoji pada sebagian tweet mengalami kerusakan "
         "karakter (double-encode) akibat re-save Excel. Kerusakan ini "
         "bersifat kosmetik karena karakter non-huruf otomatis terbuang "
         "pada tahap cleaning, sehingga tidak memengaruhi fitur model. "
         "Dataset testing diperiksa terpisah: 17.197 baris, 0 missing "
         "values, dan tidak memiliki kolom label.")

    # ---------------------------------------------------------------- 3.4
    h2(doc, "3.4 Exploratory Data Analysis (EDA)")
    para(doc,
         "EDA dilakukan untuk memahami karakteristik dataset sebelum "
         "pemodelan. Analisis yang dijalankan meliputi: (1) distribusi "
         "jumlah kelas untuk mengukur tingkat ketidakseimbangan, "
         "(2) persentase kelas dalam bentuk pie chart, (3) distribusi "
         "panjang tweet dalam satuan kata sebelum dan sesudah "
         "preprocessing, (4) frekuensi kata paling sering muncul pada "
         "seluruh dataset maupun terpisah per kelas, dan (5) word cloud "
         "untuk seluruh data serta untuk masing-masing kelas. Hasil seluruh "
         "analisis ini disajikan pada bagian 4.2.")

    # ---------------------------------------------------------------- 3.5
    h2(doc, "3.5 Text Preprocessing")
    para(doc,
         "Preprocessing dilakukan pada seluruh tweet training dengan urutan "
         "tahap sebagai berikut:")
    numbered(doc, [
        "**Case folding** — seluruh huruf diubah menjadi huruf kecil "
        "sehingga variasi kapitalisasi tidak membuat kata yang sama "
        "dianggap berbeda.",
        "**Cleaning** — menghapus URL, mention (@user), karakter non-huruf "
        "seperti angka, tanda baca, dan emoji, termasuk tanda hashtag (#) "
        "sedangkan kata setelah hashtag tetap dipertahankan karena kerap "
        "mengandung informasi. Spasi berlebihan juga dinormalkan.",
        "**Tokenisasi** — teks dipecah menjadi token kata menggunakan "
        "word_tokenize dari NLTK.",
        "**Stopword removal** — kata umum berfrekuensi tinggi dihapus, "
        "namun kata negasi (not, no, never, don't, isn't, dst.) sengaja "
        "dipertahankan agar makna kalimat tidak terbalik.",
        "**Stemming** — imbuhan dilepas ke bentuk dasar menggunakan Porter "
        "Stemmer bahasa Inggris, misalnya happier menjadi happi dan "
        "running menjadi run.",
    ])
    para(doc,
         "Contoh perubahan nyata pada tweet dari dataset ditampilkan pada "
         "Tabel 4.")
    tabel(doc,
          "Contoh tweet sebelum dan sesudah preprocessing",
          ["Tahap", "Teks"],
          [
              ["Sebelum",
               "@user when a father is dysfunctional and is so selfish he "
               "drags his kids into his dysfunction.   #run"],
              ["Sesudah", "father dysfunct selfish drag kid dysfunct run"],
              ["Sebelum",
               "#eur/usd clears 1.1400 barrier, jumps to fresh 4-week high   "
               "#blog #silver #gold #forex"],
              ["Sesudah",
               "eur usd clear barrier jump fresh week high blog silver gold forex"],
              ["Sebelum",
               "sad to hear the announcers say that \"it may have moved the "
               "player to one or two out of the lead\" #whoknows!"],
              ["Sesudah",
               "sad hear announc say may move player one two lead whoknow"],
              ["Sebelum",
               "product of the day: happy man #wine tool  who's   it's the "
               "#weekend? time to open up"],
              ["Sesudah", "product day happi man wine tool weekend time open"],
              ["Verifikasi negasi",
               "Input: I do not like this, it is not good and never will be "
               "→ Output: not like not good never (kata negasi tetap ada)"],
          ],
          lebar_kolom=[1.3, 5.2], ukuran=9)
    para(doc,
         "Dari contoh tersebut terlihat hashtag (#run, #blog, #whoknows) "
         "dihapus tandanya sedangkan kata di belakangnya dipertahankan, "
         "mention dan tanda baca terbuang, serta happy diubah menjadi "
         "happi oleh stemming. Pada data ini, 36 tweet menghasilkan teks "
         "kosong setelah seluruh tahap (keseluruhan katanya habis); tweet "
         "tersebut diberi token pengganti \"empty\" agar matriks fiturnya "
         "tidak seluruhnya nol.")

    # ---------------------------------------------------------------- 3.6
    h2(doc, "3.6 Feature Extraction (Bag of Words)")
    para(doc,
         "Teks hasil preprocessing dikonversi menjadi fitur numerik "
         "menggunakan CountVectorizer dari scikit-learn (Bag of Words). "
         "Konfigurasi dan dimensi hasilnya dirangkum pada Tabel 5.")
    tabel(doc,
          "Konfigurasi vectorizer dan dimensi matriks fitur",
          ["Aspek", "Nilai", "Keterangan"],
          [
              ["Metode", "Bag of Words (CountVectorizer)",
               "Representasi frekuensi kata"],
              ["max_features", "10.000", "Batas jumlah fitur vocabulary"],
              ["min_df", "2", "Kata harus muncul di ≥ 2 dokumen"],
              ["Vocabulary (hasil eksperimen)", "9.563 fitur",
               "Fit pada data training internal"],
              ["Dimensi matriks training", "23.536 × 9.563", "Baris × fitur"],
              ["Dimensi matriks validasi", "5.884 × 9.563",
               "Ditransformasi dengan vocabulary yang sama"],
          ],
          lebar_kolom=[2.2, 1.7, 2.6])
    para(doc,
         "Aturan pencegahan data leakage yang diterapkan: vectorizer hanya "
         "di-FIT pada data training internal, lalu digunakan untuk "
         "mentransformasi data validasi. Dengan demikian kata-kata yang "
         "hanya muncul di data validasi tidak ikut membangun vocabulary. "
         "Pada kenyataannya, vektor Bag of Words sangat jarang (sparse): "
         "sebuah tweet biasanya hanya mengaktifkan 5–10 fitur di antara "
         "9.563 dimensi.")

    # ---------------------------------------------------------------- 3.7
    h2(doc, "3.7 Pembagian Dataset (Train-Validation Split)")
    para(doc,
         "Data training dibagi menjadi dua subset dengan pembagian "
         "stratified 80:20 menggunakan random_state = 42 agar hasil "
         "reproducible. Pembagian stratified dipilih agar proporsi kelas "
         "pada kedua subset tetap sebanding — penting mengingat kondisi "
         "dataset yang imbalanced. Rinciannya ditampilkan pada Tabel 6.")
    tabel(doc,
          "Pembagian dataset training menjadi data train dan validasi",
          ["Subset", "Jumlah Data", "Kelas 0", "Kelas 1", "Proporsi Kelas 1"],
          [
              ["Training", "23.536", "21.947", "1.589", "6,75%"],
              ["Validasi", "5.884", "5.487", "397", "6,75%"],
              ["**Total**", "**29.420**", "**27.434**", "**1.986**", "**6,75%**"],
          ],
          lebar_kolom=[1.3, 1.4, 1.2, 1.1, 1.5], rata_tengah=True)
    para(doc,
         "Proporsi kelas 1 yang identik (6,75%) pada kedua subset "
         "menunjukkan pembagian berjalan sesuai desain. Data validasi ini "
         "selalu memakai distribusi asli dan tidak pernah mengalami "
         "resampling, sehingga seluruh metrik evaluasi yang dilaporkan "
         "mencerminkan performa pada kondisi data yang sebenarnya.")

    # ---------------------------------------------------------------- 3.8
    h2(doc, "3.8 Penanganan Imbalanced Data")
    para(doc,
         "Eksperimen penanganan imbalanced data dibagi menjadi lima "
         "konfigurasi: baseline (tanpa penanganan), class weight, random "
         "undersampling, random oversampling, dan SMOTE. Distribusi kelas "
         "data training pada tiap konfigurasi ditampilkan pada Tabel 7.")
    tabel(doc,
          "Distribusi kelas data training pada tiap metode penanganan",
          ["Metode", "Jumlah Sampel", "Kelas 0", "Kelas 1", "Keterangan"],
          [
              ["Baseline", "23.536", "21.947", "1.589", "Distribusi asli"],
              ["Class weight", "23.536", "21.947", "1.589",
               "Data tidak berubah; bobot kelas 0 = 0,5362 dan kelas 1 = 7,4060"],
              ["Undersampling", "3.178", "1.589", "1.589",
               "Kelas mayoritas dipangkas"],
              ["Oversampling", "43.894", "21.947", "21.947",
               "Kelas minoritas diduplikasi"],
              ["SMOTE", "43.894", "21.947", "21.947",
               "Contoh minoritas disintesis (interpolasi tetangga)"],
          ],
          lebar_kolom=[1.2, 1.2, 0.9, 0.9, 2.3], ukuran=9)
    para(doc,
         "Pencegahan data leakage menjadi aturan wajib: pembagian "
         "train-validation dilakukan lebih dulu, kemudian seluruh "
         "resampling hanya dijalankan pada data training internal. "
         "Validation set tidak pernah disentuh resampling. Keempat metode "
         "penanganan dieksperimen pada keempat algoritma sehingga "
         "menghasilkan 20 konfigurasi eksperimen, dan kelima konfigurasi "
         "pada tiap algoritma menjadi dasar analisis pengaruh penanganan "
         "imbalance pada bagian 4.9.")

    # ---------------------------------------------------------------- 3.9
    h2(doc, "3.9 Model Training (Empat Algoritma)")
    para(doc,
         "Empat algoritma dilatih dengan parameter sebagai berikut.")
    tabel(doc,
          "Parameter model training",
          ["Algoritma", "Parameter Utama", "Catatan"],
          [
              ["Logistic Regression",
               "max_iter = 2000, class_weight, random_state = 42",
               "max_iter tinggi agar konvergen pada fitur sparse"],
              ["Random Forest",
               "n_estimators = 200, n_jobs = -1, class_weight, "
               "random_state = 42",
               "200 pohon; paralelisasi CPU"],
              ["Decision Tree",
               "class_weight, random_state = 42",
               "Parameter lain memakai default scikit-learn"],
              ["SVC (linear kernel)",
               "kernel = linear, cache_size = 2048, class_weight, "
               "random_state = 42",
               "Kernel linear karena matriks sparse ~23,5k × 10k membuat "
               "kernel RBF tidak realistis secara memori"],
          ],
          lebar_kolom=[1.5, 2.6, 2.4], ukuran=9)
    para(doc,
         "Parameter class_weight hanya diaktifkan (dengan nilai "
         "'balanced') pada konfigurasi metode class weight; pada "
         "konfigurasi lain nilainya None. Resampling dilakukan dengan "
         "imbalanced-learn (RandomUnderSampler, RandomOverSampler, SMOTE) "
         "hanya pada data training. Seluruh konfigurasi dijalankan dengan "
         "random_state = 42 sehingga hasil dapat direproduksi. Waktu "
         "training tiap konfigurasi disajikan pada bagian 4.6.")

    # ---------------------------------------------------------------- 3.10
    h2(doc, "3.10 Model Evaluation")
    para(doc,
         "Evaluasi dilakukan terhadap seluruh 20 konfigurasi menggunakan "
         "data validasi (5.884 data, distribusi asli). Metrik yang "
         "dihitung: accuracy, precision, recall, dan F1-score per kelas "
         "(melalui classification report), macro F1 sebagai metrik utama "
         "pemilihan model, weighted F1 sebagai pembanding, serta confusion "
         "matrix untuk analisis kesalahan per kelas.")
    para(doc,
         "Pemilihan model tidak berdasarkan accuracy semata karena pada "
         "data dengan rasio 13,8 : 1 accuracy dapat terlihat tinggi meskipun "
         "kelas minoritas tidak terdeteksi. Macro F1 menjadi kriteria utama "
         "karena memperlakukan kedua kelas secara setara, diikuti recall "
         "kelas 1 sebagai pertimbangan sekunder — sesuai tujuan deteksi "
         "hate speech yang mengutamakan kelangkahan kasus tanpa "
         "mengorbankan kepercayaan prediksi.")


# ===========================================================================
# BAB IV HASIL DAN PEMBAHASAN
# ===========================================================================
def bab4(doc) -> None:
    h1(doc, "BAB IV HASIL DAN PEMBAHASAN")

    # ---------------------------------------------------------------- 4.1
    h2(doc, "4.1 Hasil Data Inspection")
    para(doc,
         "Data inspection menghasilkan 29.420 baris data final dari 31.950 "
         "baris file mentah setelah pembuangan tweet kosong (1 baris), "
         "duplikat dengan label bertentangan (4 konten / 27 baris), dan "
         "duplikat berlabel sama (2.502 baris dipertahankan yang pertama). "
         "Kolom yang dipakai hanya id, label, dan tweet; ~34 kolom artefak "
         "Excel dibuang saat pemuatan. Missing values pada kolom id dan "
         "label nihil, dan seluruh nilai label valid berupa angka 0 atau 1. "
         "Distribusi label pada data final ditampilkan pada Tabel 9.")
    tabel(doc,
          "Distribusi label data training final",
          ["Label", "Kategori", "Jumlah", "Persentase"],
          [
              ["0", "Non-Hate", "27.434", "93,25%"],
              ["1", "Hate/Offensive", "1.986", "6,75%"],
              ["**Total**", "", "**29.420**", "**100%**"],
          ],
          lebar_kolom=[0.9, 2.2, 1.6, 1.6], rata_tengah=True)
    para(doc,
         "Rasio kedua kelas mencapai 13,8 : 1 sehingga dataset masuk "
         "kondisi imbalanced. Kondisi inilah yang mendasari seluruh "
         "eksperimen penanganan imbalance pada laporan ini. Sementara itu, "
         "dataset testing (17.197 baris) dinyatakan tidak dipakai dalam "
         "perhitungan metrik karena tidak memiliki label.")

    # ---------------------------------------------------------------- 4.2
    h2(doc, "4.2 Hasil Exploratory Data Analysis")
    para(doc,
         "Distribusi jumlah kelas pada data training final ditampilkan "
         "pada Gambar 2, dan persentasenya pada Gambar 3. Grafik ini "
         "memvisualkan jarak yang jauh antara kelas mayoritas dan "
         "minoritas — 27.434 data non-hate berbanding 1.986 data "
         "hate/offensive.")
    gambar(doc, "class_distribution.png",
           "Distribusi jumlah kelas pada data training final")
    gambar(doc, "class_percentage.png",
           "Persentase kelas mayoritas versus minoritas")
    para(doc,
         "Gambar 4 menunjukkan distribusi panjang tweet dalam satuan kata "
         "sebelum dan sesudah preprocessing. Rata-rata tweet berisi 12,8 "
         "kata sebelum preprocessing (median 12 kata) dan menyusut menjadi "
         "7,6 kata sesudahnya (median 8 kata) akibat penghapusan mention, "
         "tanda baca, dan stopword. Panjang karakter tweet rata-rata 80,8 "
         "karakter dengan median 85 dan maksimum 273 karakter, sehingga "
         "dataset tergolong teks pendek (microblog) — karakteristik yang "
         "menyulitkan klasifikasi karena konteks per tweet terbatas.")
    gambar(doc, "tweet_length_distribution.png",
           "Distribusi panjang tweet sebelum dan sesudah preprocessing")
    para(doc,
         "Frekuensi kata paling sering muncul pada seluruh dataset "
         "ditampilkan pada Gambar 5. Kata-kata dominan seperti day, love, "
         "happi, amp, dan not merupakan kata umum percakapan harian yang "
         "muncul pada kedua kelas sehingga bersifat netral sebagai penanda "
         "kelas.")
    gambar(doc, "top_words.png",
           "Frekuensi 30 kata paling sering muncul pada seluruh dataset")
    para(doc,
         "Analisis lebih tajam diperoleh ketika frekuensi kata dipisah "
         "per kelas, sebagaimana dirangkum pada Tabel 10. Kelas non-hate "
         "didominasi kata bernuansa positif dan harian (day, love, happi, "
         "thank), sedangkan kelas hate/offensive diwarnai kata terkait "
         "isu politik, ras, dan identitas (trump, white, black, racist, "
         "obama) — pola yang memang diharapkan dari sebuah dataset hate "
         "speech.")
    tabel(doc,
          "Sepuluh kata paling sering muncul pada tiap kelas",
          ["Peringkat", "Kelas 0 (Non-Hate)", "Jumlah", "Kelas 1 (Hate/Offensive)", "Jumlah"],
          [
              ["1", "day", "2.723", "amp", "189"],
              ["2", "love", "2.658", "trump", "184"],
              ["3", "happi", "1.921", "white", "154"],
              ["4", "amp", "1.238", "not", "142"],
              ["5", "get", "1.103", "black", "117"],
              ["6", "life", "1.090", "racist", "91"],
              ["7", "thank", "1.081", "allahsoil", "89"],
              ["8", "go", "1.079", "like", "87"],
              ["9", "not", "1.078", "hate", "86"],
              ["10", "like", "1.056", "no", "81"],
          ],
          lebar_kolom=[0.8, 1.9, 0.9, 2.0, 0.9], rata_tengah=True)
    para(doc,
         "Perhatikan bahwa kata not berada di posisi 4 pada kelas 1 dan "
         "posisi 9 pada kelas 0 — bukti keputusan mempertahankan kata "
         "negasi dalam preprocessing tidak menghapus informasi yang "
         "membedakan kedua kelas. Word cloud seluruh data dan per kelas "
         "ditampilkan pada Gambar 6 sampai Gambar 8 sebagai pelengkap "
         "visualisasi frekuensi; word cloud hanya mencerminkan seberapa "
         "sering kata muncul, bukan bobot atau maknanya.")
    gambar(doc, "wordcloud_all.png",
           "Word cloud seluruh data training")
    gambar(doc, "wordcloud_class_0.png",
           "Word cloud kelas 0 (Non-Hate)")
    gambar(doc, "wordcloud_class_1.png",
           "Word cloud kelas 1 (Hate/Offensive)")

    # ---------------------------------------------------------------- 4.3
    h2(doc, "4.3 Hasil Text Preprocessing")
    para(doc,
         "Preprocessing diterapkan pada seluruh 29.420 tweet training "
         "menggunakan lima tahap yang telah diuraikan pada bagian 3.5 "
         "(contoh perubahannya ada di Tabel 4). Ringkasan hasilnya: "
         "rata-rata jumlah kata per tweet menyusut dari 12,8 menjadi 7,6 "
         "kata; hashtag dinormalisasi menjadi kata biasa; happy menjadi "
         "happi dan product menjadi product melalui stemming; 36 tweet "
         "menjadi teks kosong dan diberi token pengganti \"empty\"; serta "
         "kata negasi (not, never, no) tetap bertahan pada teks hasil "
         "preprocessing. Jumlah baris data tidak berubah oleh "
         "preprocessing karena tahap ini bersifat transformasi per "
         "dokumen, bukan penyaringan baris.")

    # ---------------------------------------------------------------- 4.4
    h2(doc, "4.4 Hasil Feature Extraction")
    para(doc,
         "CountVectorizer menghasilkan vocabulary berukuran 9.563 fitur "
         "pada data training internal (batas max_features 10.000, min_df 2), "
         "sehingga matriks fitur berdimensi 23.536 × 9.563 untuk data "
         "training dan 5.884 × 9.563 untuk data validasi. Setiap dokumen "
         "hanya mengisi sebagian kecil dimensi — pada sebuah tweet label 1 "
         "aktual berikut, tweet yang bersih menjadi \"not mock obama black "
         "brexit\" hanya mengaktifkan 5 fitur bernilai 1 (not, mock, obama, "
         "black, brexit) dari keseluruhan vocabulary; selebihnya bernilai "
         "0. Konfigurasi dan dimensi lengkap ada pada Tabel 5. Sebagai "
         "catatan, model final yang disimpan pada proyek di-fit ulang pada "
         "seluruh 29.420 data training sehingga vocabulary akhirnya "
         "mencapai batas 10.000 fitur.")

    # ---------------------------------------------------------------- 4.5
    h2(doc, "4.5 Hasil Penanganan Imbalanced Data")
    para(doc,
         "Kelima konfigurasi penanganan menghasilkan distribusi kelas "
         "training sebagaimana tercatat pada Tabel 7 dan divisualkan pada "
         "Gambar 9. Baseline dan class weight tidak mengubah jumlah "
         "sampel (bobot kelas 0 = 0,5362 dan kelas 1 = 7,4060 diberikan "
         "kepada model); undersampling memangkas kelas mayoritas hingga "
         "seimbang 1.589 : 1.589 (total 3.178); oversampling dan SMOTE "
         "menaikkan kelas minoritas hingga seimbang 21.947 : 21.947 (total "
         "43.894). Seluruh transformasi ini hanya berlaku pada data "
         "training, sedangkan data validasi tetap dengan distribusi "
         "aslinya sehingga tidak terjadi data leakage.")
    gambar(doc, "imbalance_before_after.png",
           "Distribusi kelas data training sebelum dan sesudah penanganan "
           "imbalanced data")

    # ---------------------------------------------------------------- 4.6
    h2(doc, "4.6 Hasil Model Training")
    para(doc,
         "Seluruh 20 konfigurasi berhasil dilatih. Perlu disampaikan "
         "jujur bahwa training accuracy tidak dicatat dalam hasil "
         "eksperimen — yang tersimpan hanyalah waktu training dan metrik "
         "evaluasi pada data validasi. Waktu training keempat model pada "
         "tiap metode penanganan ditampilkan pada Tabel 11.")
    tabel(doc,
          "Waktu training keempat model per metode penanganan (detik)",
          ["Model", "Baseline", "Class Weight", "Undersampling",
           "Oversampling", "SMOTE"],
          [
              ["Logistic Regression", "0,1", "0,2", "0,0", "0,2", "0,2"],
              ["Random Forest", "5,7", "6,0", "1,6", "8,2", "10,6"],
              ["Decision Tree", "4,6", "3,2", "0,4", "3,9", "4,6"],
              ["SVC (linear kernel)", "41,3", "42,9", "2,3", "184,9", "155,5"],
          ],
          lebar_kolom=[1.7, 0.9, 1.1, 1.2, 1.1, 0.9], rata_tengah=True, ukuran=9)
    para(doc,
         "Tiga pola waktu training yang terlihat: pertama, Logistic "
         "Regression adalah yang tercepat (≤ 0,2 detik) karena hanya "
         "mengoptimalkan bobot linier. Kedua, SVC paling mahal pada "
         "kondisi baseline (41,3 detik) karena optimasi marginnya, namun "
         "menjadi sangat cepat pada undersampling (2,3 detik) karena "
         "jumlah data turun drastis ke 3.178 sampel. Ketiga, justru "
         "sebaliknya SVC melambat ekstrem pada oversampling (184,9 detik) "
         "dan SMOTE (155,5 detik) karena jumlah sampel membengkak menjadi "
         "43.894 — konsekuensi logis dari kepekaan SVC terhadap jumlah "
         "data.")

    # ---------------------------------------------------------------- 4.7
    h2(doc, "4.7 Hasil Evaluasi Model")
    para(doc,
         "Evaluasi utama membandingkan keempat model pada kondisi "
         "baseline (Bag of Words, tanpa penanganan imbalance) menggunakan "
         "data validasi 5.884 sampel. Hasil lengkapnya ditampilkan pada "
         "Tabel 12.")
    tabel(doc,
          "Evaluasi empat model pada kondisi baseline (data validasi)",
          ["Model", "Accuracy", "Precision (1)", "Recall (1)", "F1 (1)",
           "Macro F1"],
          [
              ["Logistic Regression", "0,9550", "0,8267", "0,4207", "0,5576", "0,7669"],
              ["Random Forest", "0,9570", "0,7880", "0,4962", "0,6090", "0,7931"],
              ["Decision Tree", "0,9368", "0,5306", "0,5466", "0,5385", "0,7523"],
              ["SVC (linear kernel)", "0,9556", "0,7482", "0,5164", "0,6110", "0,7938"],
          ],
          lebar_kolom=[1.6, 0.9, 1.1, 0.95, 0.85, 1.0], rata_tengah=True, ukuran=9)
    para(doc,
         "Perbandingan visual kelima metrik tersebut ditampilkan pada "
         "Gambar 10. Accuracy keempat model berada di rentang sangat "
         "sempit 93,68% sampai 95,70%, sehingga accuracy saja tidak "
         "membedakan model secara bermakna. Gambar justru terlihat pada "
         "metrik kelas minoritas: recall kelas 1 hanya 0,4207–0,5466, "
         "artinya 45%–58% dari seluruh tweet hate speech pada data "
         "validasi tidak terdeteksi oleh model mana pun. Decision Tree "
         "memiliki recall tertinggi (0,5466) tetapi precision terendah "
         "(0,5306), sedangkan Logistic Regression kebalikannya: precision "
         "tertinggi (0,8267) namun recall terendah (0,4207). Macro F1 "
         "sebagai kriteria utama menempatkan SVC (0,7938) di posisi "
         "pertama, diikuti sangat ketat oleh Random Forest (0,7931).")
    gambar(doc, "model_comparison.png",
           "Perbandingan performa empat model pada kondisi baseline")

    # ---------------------------------------------------------------- 4.8
    h2(doc, "4.8 Confusion Matrix")
    para(doc,
         "Confusion matrix keempat model pada kondisi baseline "
         "ditampilkan pada Gambar 11 sampai Gambar 14, dengan peta label: "
         "baris aktual (0 = Non-Hate, 1 = Hate/Offensive) dan kolom "
         "prediksi. Nilai numeriknya dirangkum pada Tabel 13.")
    tabel(doc,
          "Confusion matrix empat model pada kondisi baseline",
          ["Model", "TN", "FP", "FN", "TP"],
          [
              ["Logistic Regression", "5.452", "35", "230", "167"],
              ["Random Forest", "5.434", "53", "200", "197"],
              ["Decision Tree", "5.295", "192", "180", "217"],
              ["SVC (linear kernel)", "5.418", "69", "192", "205"],
          ],
          lebar_kolom=[1.9, 1.1, 1.0, 1.0, 1.0], rata_tengah=True)
    para(doc,
         "Data validasi berisi 5.487 tweet non-hate dan 397 tweet hate/"
         "offensive. Interpretasi utama: angka FN (hate speech yang lolos) "
         "jauh lebih besar daripada FP pada ketiga model akurat — SVC "
         "terlewat 192 dari 397 tweet hate (recall 0,5164) sementara hanya "
         "melakukan 69 kesalahan tuduhan pada tweet normal. Decision Tree "
         "berperilaku paling berbeda: ia menangkap paling banyak hate "
         "speech (TP 217, FN 180) tetapi menuduh keliru 192 tweet normal "
         "— konsisten dengan sifat pohon yang agresif memotong ruang "
         "fitur. Pola umum ini (FN dominan) adalah cerminan langsung dari "
         "ketidakseimbangan kelas: model cenderung memprediksi kelas "
         "mayoritas, sehingga kelompok minoritas justru paling banyak "
         "terlewat.")
    gambar(doc, "confusion_matrix_random_forest.png",
           "Confusion matrix Random Forest (baseline)", lebar=4.4)
    gambar(doc, "confusion_matrix_logistic_regression.png",
           "Confusion matrix Logistic Regression (baseline)", lebar=4.4)
    gambar(doc, "confusion_matrix_decision_tree.png",
           "Confusion matrix Decision Tree (baseline)", lebar=4.4)
    gambar(doc, "confusion_matrix_svc.png",
           "Confusion matrix SVC linear kernel (baseline)", lebar=4.4)

    # ---------------------------------------------------------------- 4.9
    h2(doc, "4.9 Analisis Pengaruh Penanganan Imbalanced Data")
    para(doc,
         "Seluruh 20 konfigurasi eksperimen dirangkum pada Tabel 14 dan "
         "divisualkan pada Gambar 15. "
         "Kolom Δ Macro F1 menunjukkan perubahan macro F1 terhadap "
         "baseline pada algoritma yang sama sehingga langsung terlihat "
         "metode mana yang benar-benar menolong.")
    rows20 = []
    data20 = [
        ("Logistic Regression", "baseline", "0,9550", "0,8267", "0,4207", "0,7669", "—", "0,1"),
        ("Logistic Regression", "class weight", "0,9286", "0,4808", "0,7254", "0,7697", "+0,0028", "0,2"),
        ("Logistic Regression", "undersampling", "0,8567", "0,2995", "0,8388", "0,6796", "−0,0873", "0,0"),
        ("Logistic Regression", "oversampling", "0,9325", "0,5000", "0,7078", "0,7746", "+0,0077", "0,2"),
        ("Logistic Regression", "SMOTE", "0,8836", "0,3168", "0,6272", "0,6781", "−0,0888", "0,2"),
        ("Random Forest", "baseline", "0,9570", "0,7880", "0,4962", "0,7931", "—", "5,7"),
        ("Random Forest", "class weight", "0,9485", "0,6478", "0,5189", "0,7744", "−0,0187", "6,0"),
        ("Random Forest", "undersampling", "0,8513", "0,2835", "0,7884", "0,6659", "−0,1272", "1,6"),
        ("Random Forest", "oversampling", "0,9410", "0,5584", "0,6020", "0,7738", "−0,0193", "8,2"),
        ("Random Forest", "SMOTE", "0,8749", "0,2857", "0,5693", "0,6555", "−0,1376", "10,6"),
        ("Decision Tree", "baseline", "0,9368", "0,5306", "0,5466", "0,7523", "—", "4,6"),
        ("Decision Tree", "class weight", "0,9069", "0,3822", "0,6171", "0,7105", "−0,0418", "3,2"),
        ("Decision Tree", "undersampling", "0,7881", "0,2132", "0,7960", "0,6051", "−0,1472", "0,4"),
        ("Decision Tree", "oversampling", "0,9075", "0,3853", "0,6222", "0,7126", "−0,0397", "3,9"),
        ("Decision Tree", "SMOTE", "0,8338", "0,2080", "0,5214", "0,6016", "−0,1507", "4,6"),
        ("SVC (linear)", "baseline", "0,9556", "0,7482", "0,5164", "0,7938", "—", "41,3"),
        ("SVC (linear)", "class weight", "0,9341", "0,5089", "0,6474", "0,7671", "−0,0267", "42,9"),
        ("SVC (linear)", "undersampling", "0,8418", "0,2779", "0,8413", "0,6631", "−0,1307", "2,3"),
        ("SVC (linear)", "oversampling", "0,9325", "0,5000", "0,6196", "0,7585", "−0,0353", "184,9"),
        ("SVC (linear)", "SMOTE", "0,9028", "0,3704", "0,6297", "0,7065", "−0,0873", "155,5"),
    ]
    for baris in data20:
        rows20.append(list(baris))
    tabel(doc,
          "Hasil seluruh 20 konfigurasi eksperimen pada data validasi",
          ["Model", "Metode", "Accuracy", "Precision (1)", "Recall (1)",
           "Macro F1", "Δ Macro F1", "Waktu (s)"],
          rows20,
          lebar_kolom=[1.25, 1.0, 0.75, 0.75, 0.65, 0.65, 0.75, 0.75],
          rata_tengah=True, ukuran=8)
    para(doc,
         "Pembacaan hasil secara utuh: pertama, penanganan imbalance "
         "konsisten menaikkan recall kelas 1 pada keempat model. Contoh "
         "paling mencolok adalah SVC yang recall-nya melompat dari 0,5164 "
         "(baseline) menjadi 0,8413 (undersampling), dan Random Forest dari "
         "0,4962 menjadi 0,7884 — hate speech yang tertangkap jauh lebih "
         "banyak. Kedua, kenaikan recall ini dibayar dengan merosotnya "
         "precision: precision SVC anjlok dari 0,7482 ke 0,2779, artinya "
         "lebih dari dua pertiga tuduhan keliru. Ketiga, sebagai akibat "
         "gabungan keduanya, macro F1 justru menurun pada hampir semua "
         "konfigurasi — 16 dari 18 konfigurasi non-baseline memiliki Δ "
         "negatif. Logistic Regression adalah satu-satunya model yang "
         "memperoleh kenaikan macro F1 melalui penanganan imbalance: "
         "+0,0077 pada oversampling dan +0,0028 pada class weight.")
    para(doc,
         "Implikasinya penting untuk ditegaskan dengan jujur: pada dataset "
         "ini, baseline Random Forest dan SVC sudah sangat baik sehingga "
         "resampling yang agresif justru merusak keseimbangan precision-"
         "recall; sedangkan pada Logistic Regression yang recall-nya "
         "paling lemah (0,4207), oversampling justru menolong. Artinya "
         "manfaat penanganan imbalance bersifat spesifik per model, bukan "
         "jaminan mutlak. Jika tujuannya menangkap sebanyak mungkin hate "
         "speech (prioritas recall), undersampling/class weight pada SVC "
         "dan Random Forest layak dipakai dengan konsekuensi banyak false "
         "alarm; jika tujuannya keseimbangan kedua kelas (prioritas macro "
         "F1), SVC baseline tetap yang terbaik. Keputusan selalu diukur "
         "dengan macro F1 dan recall kelas 1, bukan accuracy.")
    gambar(doc, "imbalance_performance_comparison.png",
           "Perbandingan macro F1 dan recall kelas 1 tiap model sebelum "
           "dan sesudah penanganan imbalance")

    # ---------------------------------------------------------------- 4.10
    h2(doc, "4.10 Perbandingan Hasil dengan Jurnal")
    para(doc,
         "Hasil implementasi dibandingkan dengan akurasi yang dilaporkan "
         "pada jurnal referensi (Naik et al., 2024) yang menggunakan "
         "metodologi sama: dataset identik, Bag of Words, dan keempat "
         "algoritma yang sama. Perbandingannya ditampilkan pada Tabel 15.")
    tabel(doc,
          "Perbandingan akurasi implementasi dengan jurnal referensi",
          ["Model", "Akurasi Jurnal", "Akurasi Implementasi (baseline)", "Analisis"],
          [
              ["Random Forest", "95%", "95,70%", "Setara — implementasi 0,7 poin lebih tinggi"],
              ["SVC", "95%", "95,56%", "Setara — implementasi 0,6 poin lebih tinggi"],
              ["Logistic Regression", "94%", "95,50%", "Implementasi 1,5 poin lebih tinggi"],
              ["Decision Tree", "93%", "93,68%", "Setara — implementasi 0,7 poin lebih tinggi"],
          ],
          lebar_kolom=[1.4, 1.1, 1.8, 2.4], ukuran=9)
    para(doc,
         "Selisih terbesar hanya 1,5 poin persentase (Logistic "
         "Regression) dan selebihnya di bawah 1 poin — pada dasarnya "
         "setara mengingat jurnal melaporkan angka akurasi dalam bentuk "
         "bulat. Kesamaan ini wajar karena dataset, representasi fitur, "
         "maupun algoritma yang digunakan identik. Sejumlah perbedaan "
         "metodologis perlu dicatat: pertama, jurnal melaporkan akurasi "
         "dalam bentuk persen bulat tanpa rincian precision/recall per "
         "kelas, sehingga perbandingan mendetail (terutama pada kelas "
         "minoritas) tidak dapat dilakukan terhadap angka jurnal. Kedua, "
         "abstrak jurnal menyebut Word2Vec sementara bagian metodologi "
         "jurnal sendiri menyebut bag-of-words — implementasi ini mengikuti "
         "bagian metodologi (Bag of Words). Ketiga, jurnal tidak "
         "mengeksperimenkan penanganan imbalanced data, padahal kondisi "
         "dataset 13,8 : 1 membuat analisis tersebut krusial — aspek yang "
         "justru menjadi kontribusi utama laporan ini. Keempat, terdapat "
         "selisih 12 baris data antara file dataset yang tersedia (31.950) "
         "dan klaim jurnal (31.962) akibat file pernah disimpan ulang "
         "melalui Excel.")
    para(doc,
         "Dari sisi terminologi, jurnal mendeskripsikan label sebagai "
         "positif/negatif pada kerangka sentiment analysis, namun telaah "
         "sumber dataset dan inspeksi contoh tweet aktual (bagian 3.3 dan "
         "4.1) menegaskan bahwa labelnya adalah non-hate versus hate/"
         "offensive. Karena itu perbandingan dilakukan pada tingkat akurasi "
         "klasifikasi dua kelas, sementara penyebutan label pada laporan "
         "ini selalu memakai istilah hate speech classification.")

    # ---------------------------------------------------------------- 4.11
    h2(doc, "4.11 Analisis Model Terbaik")
    para(doc,
         "Berdasarkan kriteria pemilihan yang ditetapkan — macro F1 "
         "sebagai metrik utama, diikuti recall kelas minoritas dan "
         "accuracy sebagai pertimbangan sekunder — model terbaik adalah "
         "**SVC (linear kernel) pada konfigurasi baseline (Bag of Words, "
         "tanpa penanganan imbalance)** dengan macro F1 0,7938. Metrik "
         "lengkapnya ditampilkan pada Tabel 16.")
    tabel(doc,
          "Metrik lengkap model terbaik: SVC linear kernel (baseline)",
          ["Metrik", "Nilai"],
          [
              ["Accuracy", "0,9556"],
              ["Precision kelas 0 (Non-Hate)", "0,9658"],
              ["Recall kelas 0 (Non-Hate)", "0,9874"],
              ["Precision kelas 1 (Hate/Offensive)", "0,7482"],
              ["Recall kelas 1 (Hate/Offensive)", "0,5164"],
              ["**Macro F1**", "**0,7938**"],
              ["Weighted F1", "0,9518"],
              ["Confusion matrix", "TN = 5.418, FP = 69, FN = 192, TP = 205"],
              ["Waktu training", "41,3 detik"],
          ],
          lebar_kolom=[3.4, 3.1])
    para(doc,
         "Analisis keunggulan: SVC mengungguli model lain karena "
         "menawarkan kombinasi paling seimbang antara kedua kelas — "
         "precision kelas 1 yang relatif tinggi (0,7482, artinya 75% "
         "tuduhan hate speech-nya benar) berpadu dengan recall tertinggi "
         "kedua (0,5164), sehingga harmoniknya (F1 kelas 1 = 0,6110) "
         "tertinggi di antara keempat model. Margin yang ditemukan SVM "
         "pada ruang fitur sparse terbukti lebih robust dibanding batas "
         "keputusan pohon (Decision Tree) maupun sigmoid logistik. "
         "Catatan objektif: keunggulan SVC atas Random Forest sangat tipis "
         "(selisih macro F1 hanya 0,0007) sementara waktu training-nya "
         "7,2 kali lebih lama (41,3 detik berbanding 5,7 detik). Random "
         "Forest layak menjadi alternatif apabila efisiensi waktu menjadi "
         "pertimbangan, namun berdasarkan kriteria yang ditetapkan, SVC "
         "baseline berhak sebagai model terbaik.")

    # ---------------------------------------------------------------- 4.12
    h2(doc, "4.12 Analisis Kesalahan Klasifikasi")
    para(doc,
         "Pada model terbaik (SVC baseline) terdapat 261 kesalahan "
         "klasifikasi dari 5.884 data validasi: 192 False Negative (hate "
         "speech yang lolos) dan 69 False Positive (tweet normal yang "
         "keliru dituduh hate speech). Contoh tweet aktual dari kedua "
         "jenis kesalahan tersebut ditampilkan pada Tabel 17.")
    tabel(doc,
          "Contoh kesalahan klasifikasi model SVC (baseline)",
          ["Jenis", "Contoh Tweet", "Analisis"],
          [
              ["FN",
               "\"crazed woman 'launched sick attack on muslim cab driver "
               "over 7 fare' | #islamaphobia\"",
               "Mengandung istilah bermuatan (attack, islamaphobia) namun "
               "lolos — konteks dan sinonim tidak tertangkap BoW"],
              ["FN",
               "@user arise sir mo farah. this is my country you "
               "#islamophobic #immigrant hating chumps.",
               "Sebagian sinyal kebencian berada pada kata yang dihapus "
               "preprocessing atau keluar vocabulary (min_df = 2)"],
              ["FN",
               "in queue with basket of food shopping, 50's guy says "
               "\"give us a smile\". think my response was a first ...",
               "Konteks sarkastik; makna tersirat tidak terlihat pada urutan "
               "kata yang telah dipreteli Bag of Words"],
              ["FN",
               "@user my #santaproject is to not shop at @user as long as "
               "they suppo #trump brands. #hate ...",
               "Tweet bernada boikot/keberatan dengan label 1; batas antara "
               "kritik dan hate speech bersifat subjektif"],
              ["FP",
               "red white and blue! #4th #summer #fashion#colors...#white#blue "
               "#necklace",
               "Kata white dan black yang dominan pada kelas 1 muncul pada "
               "tweet fesyen netral sehingga memicu prediksi hate"],
              ["FP",
               "@user the gop electorate had many oppounities to declare "
               "@user unfit before judge comments #biher #muslim #immigrants",
               "Kata muslim dan immigrants yang berasosiasi dengan kelas 1 "
               "memicu prediksi keliru pada tweet politik netral"],
              ["FP",
               "banner #merry #christmas and #new #year #freepik #ad "
               "#decoration newyear",
               "Tweet netral dengan kombinasi kata tak lazim (spam hashtag) "
               "yang berada di luar pola kelas 0 dominan"],
              ["FP",
               "you may encounter many defeats, but you must not be "
               "defeated.  #life   #quotes",
               "Kata defeats/defeated bermuatan negatif secara leksikal "
               "meskipun isi tweet adalah motivasi"],
          ],
          lebar_kolom=[0.5, 3.0, 3.0], ukuran=8)
    para(doc,
         "Secara kuantitatif, pola kesalahan menunjukkan tiga penyebab "
         "utama. Pertama, **ketidakseimbangan kelas**: dengan hanya 1.589 "
         "sampel kelas 1 pada data training, model belajar batas keputusan "
         "yang condong ke kelas 0 sehingga False Negative (192) hampir tiga "
         "kali lipat False Positive (69). Kedua, **keterbatasan Bag of "
         "Words**: representasi frekuensi kata tanpa urutan membuat model "
         "kehilangan konteks, sinonim, dan sarkasme; kata-kata yang jarang "
         "muncul ganda (min_df = 2) juga gugur dari vocabulary sehingga "
         "sinyal kebencian spesifik bisa lenyap sebelum model melihatnya. "
         "Ketiga, **subjektivitas label**: beberapa contoh FN dan FP di "
         "atas merupakan kasus yang wajar diperselisihkan manusia — "
         "menunjukkan ambang batas antara kritik/lelucon dan hate speech "
         "memang tidak sepenuhnya tegas, sebagaimana dibuktikan pula oleh "
         "temuan 4 konten berlabel bertentangan pada data inspection.")
    para(doc,
         "Analisis ini memperkuat temuan bagian 4.9: model mana pun pada "
         "representasi Bag of Words masih menyisakan 45%–58% hate speech "
         "yang tidak tertangkap, sehingga penanganan imbalance bertujuan "
         "memperbaiki kelemahan tersebut — dengan catatan trade-off "
         "precision yang harus dikelola, bukan diabaikan.")


# ===========================================================================
# BAB V PENUTUP
# ===========================================================================
def bab5(doc) -> None:
    h1(doc, "BAB V PENUTUP")

    # ---------------------------------------------------------------- 5.1
    h2(doc, "5.1 Kesimpulan")
    para(doc,
         "Berdasarkan seluruh eksperimen yang telah dijalankan, adapun "
         "beberapa kesimpulan yang dapat diambil adalah sebagai berikut:")
    numbered(doc, [
        "Implementasi pipeline Machine Learning untuk klasifikasi hate "
        "speech berjalan lengkap dari data mentah hingga evaluasi: 31.950 "
        "baris file mentah divalidasi menjadi 29.420 baris data final, "
        "dibagi stratified 80:20 (23.536 train / 5.884 validasi), "
        "diubah menjadi fitur Bag of Words, dilatih dengan empat algoritma "
        "pada lima konfigurasi penanganan imbalance (20 konfigurasi total), "
        "dan seluruh hasil disimpan serta dapat direproduksi.",

        "Preprocessing teks berhasil menyiapkan data tweet: urutan lima "
        "tahap (case folding, cleaning, tokenisasi, stopword removal "
        "dengan pengecualian kata negasi, dan stemming Porter) menurunkan "
        "rata-rata jumlah kata per tweet dari 12,8 menjadi 7,6 kata; 36 "
        "tweet menghasilkan teks kosong dan diberi token pengganti "
        "\"empty\"; dan 29.420 baris data tetap utuh karena preprocessing "
        "bersifat transformasi per dokumen.",

        "Representasi Bag of Words menghasilkan vocabulary 9.563 fitur "
        "(batas max_features 10.000, min_df 2) dengan matriks fitur "
        "23.536 × 9.563 pada data training dan 5.884 × 9.563 pada data "
        "validasi; vectorizer hanya di-fit pada data training internal "
        "sehingga tidak terjadi kebocoran informasi dari data validasi.",

        "Performa keempat model pada kondisi baseline: accuracy 93,68%–"
        "95,70%, macro F1 0,7523–0,7938, dan recall kelas hate speech "
        "0,4207–0,5466. Accuracy keempat model sangat berdekatan dan "
        "menyesatkan sebagai acuan tunggal, karena recall kelas minoritas "
        "menunjukkan 45%–58% tweet hate speech belum terdeteksi oleh "
        "model mana pun.",

        "Model terbaik adalah **SVC (linear kernel) pada konfigurasi "
        "baseline** dengan macro F1 0,7938, accuracy 0,9556, precision "
        "kelas 1 0,7482, dan recall kelas 1 0,5164 (TN = 5.418, FP = 69, "
        "FN = 192, TP = 205). Keunggulan atas Random Forest sangat tipis "
        "(0,0007 macro F1) sehingga Random Forest tetap alternatif yang "
        "layak pertimbangan bila efisiensi waktu penting (5,7 detik vs "
        "41,3 detik).",

        "Penanganan imbalanced data menaikkan recall kelas 1 pada "
        "keempat model (contoh: SVC dari 0,5164 ke 0,8413 melalui "
        "undersampling), namun precision menurun tajam sehingga macro F1 "
        "justru menurun pada 16 dari 18 konfigurasi non-baseline. Hanya "
        "Logistic Regression yang memperoleh kenaikan macro F1 melalui "
        "penanganan imbalance: +0,0077 (oversampling) dan +0,0028 (class "
        "weight). Kesimpulannya, manfaat penanganan imbalance bersifat "
        "spesifik per model dan harus dinilai dengan macro F1 serta recall "
        "kelas 1 — bukan accuracy — dan penerapannya harus disesuaikan "
        "dengan prioritas: recall bila mengutamakan deteksi, macro F1 bila "
        "mengutamakan keseimbangan.",

        "Hasil implementasi setara dengan jurnal referensi: selisih "
        "akurasi terbesar hanya 1,5 poin persentase dan selebihnya di bawah "
        "1 poin. Kontribusi tambahan laporan ini dibanding jurnal adalah "
        "pelaporan metrik kelas minoritas (precision, recall, F1, macro F1, "
        "confusion matrix) serta eksperimen sistematis penanganan "
        "imbalanced data yang tidak dieksplorasi dalam jurnal.",
    ])

    # ---------------------------------------------------------------- 5.2
    h2(doc, "5.2 Saran")
    para(doc,
         "Berdasarkan keterbatasan hasil eksperimen tersebut, penulis "
         "menyampaikan beberapa saran untuk pengembangan lebih lanjut:")
    bullets(doc, [
        "**Mencoba representasi fitur lain** — TF-IDF dan word embedding "
        "(Word2Vec, GloVe, atau indikasi BERT) layak diuji sebagai "
        "pembanding Bag of Words karena mampu menangkap bobot kata dan "
        "konteks yang tidak mampu diwakili frekuensi kemunculan semata.",

        "**Menangani keterbatasan konteks Bag of Words** — kesalahan "
        "klasifikasi banyak dipicu hilangnya konteks dan sarkasme; model "
        "berbasis urutan (LSTM/Transformer) berpotensi menekan kasus false "
        "negative yang kini lolos.",

        "**Menambah data kelas minoritas** — recall kelas 1 terkendala "
        "hanya 1.589 sampel training; penambahan data berlabel hate speech "
        "atau augmentasi data yang lebih canggih (misalnya back-translation) "
        "dapat menjadi alternatif agresif yang tidak merusak precision "
        "seperti undersampling.",

        "**Melakukan tuning hyperparameter** — grid/random search pada "
        "C, n_estimators, kedalaman pohon, serta penyesuaian ambang "
        "keputusan (threshold) dapat menggeser titik optimal trade-off "
        "precision-recall tanpa mengubah data.",

        "**Mengkaji ulang subjektivitas label** — temuan konten berlabel "
        "bertentangan dan kasus ambigu menunjukkan peluang untuk "
        "melakukan pengecekan anotasi pada sampel-sampel yang sering "
        "disalahklasifikasi, atau menggunakan rata-rata beberapa labeler.",
    ])


# ===========================================================================
# DAFTAR PUSTAKA
# ===========================================================================
def daftar_pustaka(doc) -> None:
    h1(doc, "DAFTAR PUSTAKA")

    referensi = [
        "Bird, S., Klein, E., & Loper, E. (2009). Natural Language "
        "Processing with Python: Analyzing Text with the Natural Language "
        "Toolkit. O'Reilly Media.",

        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",

        "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. "
        "(2002). SMOTE: Synthetic Minority Over-sampling Technique. "
        "Journal of Artificial Intelligence Research, 16, 321–357.",

        "Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. Machine "
        "Learning, 20(3), 273–297.",

        "He, H., & Garcia, E. A. (2009). Learning from Imbalanced Data. "
        "IEEE Transactions on Knowledge and Data Engineering, 21(9), "
        "1263–1285.",

        "imbalanced-learn. (2024). Documentation. Diakses dari "
        "https://imbalanced-learn.org/stable/",

        "Naik, R. R., Gautam, S., Jadeja, A., Joisar, H., & Rathore, N. "
        "(2024). Social Media Sentiment Analysis Using Twitter Dataset. "
        "2024 1st International Conference on Cognitive, Green and "
        "Ubiquitous Computing (IC-CGU). Institute of Electrical and "
        "Electronics Engineers (IEEE). "
        "https://doi.org/10.1109/IC-CGU58078.2024.10530694",

        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, "
        "B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., "
        "Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, "
        "M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine "
        "Learning in Python. Journal of Machine Learning Research, 12, "
        "2825–2830.",

        "Porter, M. F. (1980). An Algorithm for Suffix Stripping. Program, "
        "14(3), 130–137.",

        "Rahul, V. K. (2018). Twitter Hate Speech [Dataset]. Kaggle. "
        "Diakses dari https://www.kaggle.com/datasets/vkrahul/"
        "twitter-hate-speech",
    ]
    for i, ref in enumerate(referensi, 1):
        p = para(doc, f"[{i}]  {ref}", indent=0.4, space_after=8)
        p.paragraph_format.first_line_indent = Inches(-0.4)
