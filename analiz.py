import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# Veri setini yükleme
print("Veri seti yükleniyor...")
ego_id = "348"  # Kullanacağınız ego ağının numarası (348, 414, 0, 107 vb.)
file_path = f"facebook/{ego_id}.edges"

try:
    G = nx.read_edgelist(file_path, nodetype=int)
    print(f"'{ego_id}' numaralı ego ağı başarıyla yüklendi!")
except FileNotFoundError:
    print(f"Hata: '{file_path}' dosyası bulunamadı!")
    print("Lütfen dosya adını ve dosya yolunu kontrol edin.")
    exit()

# Ağ hakkında temel bilgiler
print("\n--- AĞ BİLGİLERİ ---")
print(f"Düğüm sayısı: {G.number_of_nodes()}")
print(f"Kenar sayısı: {G.number_of_edges()}")

print("\nTemel analiz tamamlandı!")

# 2. ÜNİTEDEN ÖLÇÜMLER
print("\n--- 2. ÜNİTEDEN ÖLÇÜMLER ---")

# 1. Ağ Yoğunluğu
yogunluk = nx.density(G)
print(f"Ağ Yoğunluğu: {yogunluk:.6f}")
print(f"Bu değer, olası tüm bağlantıların %{yogunluk*100:.2f}'inin var olduğunu gösterir.")

# 2. Derece Dağılımı
print("\nDerece dağılımı hesaplanıyor...")
derece_dizisi = [d for n, d in G.degree()]
ort_derece = sum(derece_dizisi) / len(derece_dizisi)
print(f"Ortalama Derece: {ort_derece:.2f}")

# Derece dağılımını görselleştirme
plt.figure(figsize=(10, 6))
plt.hist(derece_dizisi, bins=20, alpha=0.7)
plt.xlabel('Derece')
plt.ylabel('Düğüm Sayısı')
plt.title(f'Ego Ağı {ego_id} - Derece Dağılımı')
plt.grid(True, alpha=0.3)
plt.savefig(f"ego_{ego_id}_derece_dagilimi.png")
plt.close()
print(f"Derece dağılımı grafiği kaydedildi: ego_{ego_id}_derece_dagilimi.png")

# 3. ÜNİTEDEN ÖLÇÜMLER
print("\n--- 3. ÜNİTEDEN ÖLÇÜMLER ---")

# Ağın bağlantılı olup olmadığını kontrol etme
print("Ağın bağlantı yapısı kontrol ediliyor...")
if nx.is_connected(G):
    en_büyük_bileşen = G
    print("Ağ tamamen bağlantılıdır.")
else:
    # Bağlantılı bileşenleri bulma
    bileşenler = list(nx.connected_components(G))
    print(f"Ağ bağlantılı değil. {len(bileşenler)} ayrı bileşen var.")
    
    # En büyük bileşeni bulma
    en_büyük = max(bileşenler, key=len)
    en_büyük_bileşen = G.subgraph(en_büyük)
    print(f"En büyük bileşende {en_büyük_bileşen.number_of_nodes()} düğüm var.")

# 1. Kümelenme Katsayısı
print("\nKümelenme katsayısı hesaplanıyor...")
kume_katsayisi = nx.average_clustering(G)
print(f"Ortalama Kümelenme Katsayısı: {kume_katsayisi:.6f}")
print("Bu değer, ağın yerel yoğunluğunu gösterir. 1'e yakın değerler yüksek kümelenmeyi ifade eder.")

# 2. Ortalama Yol Uzunluğu
print("\nOrtalama yol uzunluğu hesaplanıyor...")
try:
    ort_yol = nx.average_shortest_path_length(en_büyük_bileşen)
    print(f"Ortalama Yol Uzunluğu: {ort_yol:.4f}")
    print(f"Bu değer, ağdaki herhangi iki düğüm arasındaki ortalama adım sayısıdır.")
    
    # Küçük dünya özelliği kontrolü
    # Rassal ağ oluştur ve onun ortalama yol uzunluğunu bul
    rassal_G = nx.gnm_random_graph(en_büyük_bileşen.number_of_nodes(), en_büyük_bileşen.number_of_edges())
    while not nx.is_connected(rassal_G):
        rassal_G = nx.gnm_random_graph(en_büyük_bileşen.number_of_nodes(), en_büyük_bileşen.number_of_edges())
    
    rassal_ort_yol = nx.average_shortest_path_length(rassal_G)
    rassal_kume = nx.average_clustering(rassal_G)
    
    print(f"\nRassal ağ karşılaştırması:")
    print(f"Gerçek ağ ortalama yol: {ort_yol:.4f}, kümelenme: {kume_katsayisi:.4f}")
    print(f"Rassal ağ ortalama yol: {rassal_ort_yol:.4f}, kümelenme: {rassal_kume:.4f}")
    
    if ort_yol <= rassal_ort_yol * 1.1 and kume_katsayisi >= rassal_kume * 5:
        print("Bu ağ 'Küçük Dünya' özelliği göstermektedir.")
    else:
        print("Bu ağ tipik 'Küçük Dünya' özelliği göstermemektedir.")
    
except Exception as e:
    print(f"Ortalama yol uzunluğu hesaplanamadı: {e}")


    # TOPLULUK BELİRLEME
print("\n--- TOPLULUK BELİRLEME ---")

try:
    import community as community_louvain
except ImportError:
    print("Community kütüphanesi bulunamadı. Yükleniyor...")
    import os
    os.system("pip install python-louvain")
    import community as community_louvain

# Louvain algoritması ile topluluk tespiti
print("Topluluklar tespit ediliyor...")
topluluklar = community_louvain.best_partition(G)
print("Topluluklar tespit edildi!")

# Topluluk istatistikleri
topluluk_sayısı = max(topluluklar.values()) + 1
print(f"Tespit edilen topluluk sayısı: {topluluk_sayısı}")

# Her topluluktaki düğüm sayısını hesapla
topluluk_boyutları = {}
for topluluk_id in range(topluluk_sayısı):
    topluluk_boyutları[topluluk_id] = list(topluluklar.values()).count(topluluk_id)

# En büyük toplulukları göster
print("\nEn büyük 5 topluluk:")
for topluluk_id, boyut in sorted(topluluk_boyutları.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"Topluluk {topluluk_id}: {boyut} düğüm (%{100*boyut/G.number_of_nodes():.2f})")

# Topluluk boyutlarını görselleştirme
plt.figure(figsize=(12, 6))
plt.bar(topluluk_boyutları.keys(), topluluk_boyutları.values())
plt.xlabel('Topluluk ID')
plt.ylabel('Düğüm Sayısı')
plt.title(f'Ego Ağı {ego_id} - Topluluk Boyutları')
plt.grid(True, axis='y', alpha=0.3)
plt.savefig(f"ego_{ego_id}_topluluk_boyutlari.png")
plt.close()
print(f"Topluluk boyutları grafiği kaydedildi: ego_{ego_id}_topluluk_boyutlari.png")

# MERKEZİLİK ÖLÇÜLERİ
print("\n--- MERKEZİLİK ÖLÇÜLERİ ---")

# 1. Derece Merkeziliği
print("Derece merkeziliği hesaplanıyor...")
derece_merkeziligi = nx.degree_centrality(G)
print("Derece merkeziliği hesaplandı!")

# En yüksek derece merkeziliğine sahip düğümler
print("\nEn yüksek derece merkeziliğine sahip 10 düğüm:")
for düğüm, değer in sorted(derece_merkeziligi.items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"Düğüm {düğüm}: {değer:.4f}")

# 2. Arasındalık Merkeziliği
print("\nArasındalık merkeziliği hesaplanıyor (bu işlem zaman alabilir)...")
try:
    arasindalik_merkeziligi = nx.betweenness_centrality(G, k=50)  # k=50 yaklaşık hesaplama için
    print("Arasındalık merkeziliği hesaplandı!")
    
    print("\nEn yüksek arasındalık merkeziliğine sahip 10 düğüm:")
    for düğüm, değer in sorted(arasindalik_merkeziligi.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"Düğüm {düğüm}: {değer:.4f}")
except Exception as e:
    print(f"Arasındalık merkeziliği hesaplanamadı: {e}")

# Sonuçları bir dosyaya kaydetme
print("\nMerkezilik sonuçları dosyaya kaydediliyor...")
with open(f"ego_{ego_id}_merkezilik_sonuclari.txt", "w", encoding="utf-8") as f:
    f.write(f"EGO AĞI {ego_id} - MERKEZİLİK ÖLÇÜLERİ\n")
    f.write("=====================================\n\n")
    
    f.write("DERECE MERKEZİLİĞİ (İlk 20)\n")
    f.write("--------------------------\n")
    for düğüm, değer in sorted(derece_merkeziligi.items(), key=lambda x: x[1], reverse=True)[:20]:
        f.write(f"Düğüm {düğüm}: {değer:.6f}\n")
    
    if 'arasindalik_merkeziligi' in locals():
        f.write("\nARASINDALIK MERKEZİLİĞİ (İlk 20)\n")
        f.write("-------------------------------\n")
        for düğüm, değer in sorted(arasindalik_merkeziligi.items(), key=lambda x: x[1], reverse=True)[:20]:
            f.write(f"Düğüm {düğüm}: {değer:.6f}\n")

print(f"Merkezilik sonuçları 'ego_{ego_id}_merkezilik_sonuclari.txt' dosyasına kaydedildi.")

print("\n--- ANALİZ TAMAMLANDI ---")
print(f"Ego Ağı {ego_id} başarıyla analiz edildi.")
print("Tüm sonuçlar ve grafikler proje klasörüne kaydedildi.")
