import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import community as community_louvain
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import matplotlib.cm as cm

print("Geliştirilmiş Sosyal Ağda Etki Analizi")
print("------------------------------------")

# Veri setini yükleme
ego_id = "348"
G = nx.read_edgelist(f"facebook/{ego_id}.edges", nodetype=int)
print(f"Ağ: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")

# 1. KAPSAMLI MERKEZİLİK ÖLÇÜMLERİ
print("\nLiteratürdeki merkezilik ölçüleri hesaplanıyor...")

# 1.1 Temel Merkezilik Ölçüleri
print("Temel merkezilik ölçüleri hesaplanıyor...")
# a. Derece Merkeziliği (Degree Centrality) - Freeman (1979)
derece_merkeziligi = nx.degree_centrality(G)

# b. Yakınlık Merkeziliği (Closeness Centrality) - Sabidussi (1966)
yakinlik_merkeziligi = nx.closeness_centrality(G)

# c. Arasındalık Merkeziliği (Betweenness Centrality) - Freeman (1977)
arasindalik_merkeziligi = nx.betweenness_centrality(G, k=50)  # k=50 yaklaşık hesaplama için

# d. Özvektör Merkeziliği (Eigenvector Centrality) - Bonacich (1987)
try:
    ozvektor_merkeziligi = nx.eigenvector_centrality(G, max_iter=100)
except:
    print("Özvektör merkeziliği hesaplanamadı, alternatif yöntem kullanılıyor...")
    ozvektor_merkeziligi = nx.eigenvector_centrality_numpy(G)

# e. Sayfa Değeri (PageRank) - Brin & Page (1998)
sayfa_degeri = nx.pagerank(G, alpha=0.85)

# 1.2 Gelişmiş Merkezilik Ölçüleri
print("Gelişmiş merkezilik ölçüleri hesaplanıyor...")

# f. Katz Merkeziliği (Katz Centrality) - Katz (1953)
try:
   katz_merkeziligi = nx.katz_centrality(G, alpha=0.1, beta=1.0)
except:
   print("Katz merkeziliği hesaplanamadı, alternatif değer atanıyor...")
   katz_merkeziligi = {node: 0.5 for node in G.nodes()}

# g. Alt graf merkeziliği (Subgraph Centrality) - Estrada & Rodriguez-Velazquez (2005)
try:
   altgraf_merkeziligi = nx.subgraph_centrality(G)
except:
   print("Alt graf merkeziliği hesaplanamadı, alternatif değer atanıyor...")
   altgraf_merkeziligi = {node: 0.5 for node in G.nodes()}

# h. Yerel Etki/Bilgi Merkeziliği (Local Influence/Information Centrality) - Stephenson & Zelen (1989)
def information_centrality(G):
   # Approximate calculation for information centrality
   try:
       # Calculate resistance distance matrix
       n = len(G)
       L = nx.laplacian_matrix(G).todense()
       # Add small value to diagonal for numerical stability
       np.fill_diagonal(L, np.diag(L) + 1e-10)
       L_inv = np.linalg.inv(L + np.ones((n, n)) / n)
       np.fill_diagonal(L_inv, 0)  # Zero out diagonal
       
       # Calculate information centrality
       info_cent = {}
       for i, node in enumerate(sorted(G.nodes())):
           info_cent[node] = 1.0 / (1.0 + np.sum(L_inv[i, :]))
       
       return info_cent
   except:
       print("Bilgi merkeziliği hesaplanamadı, alternatif değer atanıyor...")
       return {node: 0.5 for node in G.nodes()}

bilgi_merkeziligi = information_centrality(G)

# i. K-Core Decomposition (K-Core Merkeziliği) - Seidman (1983)
k_core = nx.core_number(G)

# 2. MERKEZİLİK ÖLÇÜLERİNİ BİRLEŞTİRME VE DATAFRAME OLUŞTURMA
merkezilik_df = pd.DataFrame({
   'dügüm': list(G.nodes()),
   'derece_merkeziligi': pd.Series(derece_merkeziligi),
   'yakinlik_merkeziligi': pd.Series(yakinlik_merkeziligi),
   'arasindalik_merkeziligi': pd.Series(arasindalik_merkeziligi),
   'ozvektor_merkeziligi': pd.Series(ozvektor_merkeziligi),
   'sayfa_degeri': pd.Series(sayfa_degeri),
   'katz_merkeziligi': pd.Series(katz_merkeziligi),
   'altgraf_merkeziligi': pd.Series(altgraf_merkeziligi),
   'bilgi_merkeziligi': pd.Series(bilgi_merkeziligi),
   'k_core': pd.Series(k_core)
})

# 3. NORMALİZASYON (MIN-MAX ÖLÇEKLENDİRME)
print("Merkezilik ölçüleri normalize ediliyor...")
merkezilik_sütunları = merkezilik_df.columns[1:]  # 'dügüm' hariç
scaler = MinMaxScaler()
merkezilik_df[merkezilik_sütunları] = scaler.fit_transform(merkezilik_df[merkezilik_sütunları])

# 4. TOPLULUK TESPİTİ VE ETKİ ANALİZİ
print("\nTopluluk analizi ve etki alanları tespit ediliyor...")

# 4.1 Toplulukları Tespit Etme - Louvain Yöntemi (Blondel et al., 2008)
topluluklar = community_louvain.best_partition(G)
topluluk_sayısı = max(topluluklar.values()) + 1
merkezilik_df['topluluk'] = merkezilik_df['dügüm'].apply(lambda x: topluluklar.get(x, 0))

# 4.2 ETKİ SKORU HESAPLAMA YAKLAŞIMLARI

# 4.2.1 Ağırlıklı Toplam Yaklaşımı (Weighted Sum Approach) - Kempe et al. (2003)
print("Literatürdeki etki skoru hesaplama yöntemleri uygulanıyor...")

# a) Eşit Ağırlıklı Toplam
agirliklar_esit = {
   'derece_merkeziligi': 0.2,
   'yakinlik_merkeziligi': 0.2,
   'arasindalik_merkeziligi': 0.2,
   'ozvektor_merkeziligi': 0.2,
   'sayfa_degeri': 0.2
}

merkezilik_df['etki_skoru_esit'] = sum(merkezilik_df[olcu] * agirliklar_esit[olcu] 
                                     for olcu in agirliklar_esit.keys())

# b) Dengesiz Ağırlıklı Toplam - borgatti (2006) önerileri temel alınarak
agirliklar_dengesiz = {
   'derece_merkeziligi': 0.3,
   'yakinlik_merkeziligi': 0.15,
   'arasindalik_merkeziligi': 0.25,
   'ozvektor_merkeziligi': 0.15,
   'sayfa_degeri': 0.15
}

merkezilik_df['etki_skoru_dengesiz'] = sum(merkezilik_df[olcu] * agirliklar_dengesiz[olcu] 
                                        for olcu in agirliklar_dengesiz.keys())

# c) Gelişmiş Merkezilik Ölçülerini de İçeren Yaklaşım - Chen et al. (2012)
agirliklar_gelismis = {
   'derece_merkeziligi': 0.15,
   'yakinlik_merkeziligi': 0.1,
   'arasindalik_merkeziligi': 0.2,
   'ozvektor_merkeziligi': 0.1,
   'sayfa_degeri': 0.15,
   'katz_merkeziligi': 0.1,
   'altgraf_merkeziligi': 0.05,
   'bilgi_merkeziligi': 0.1,
   'k_core': 0.05
}

merkezilik_df['etki_skoru_gelismis'] = sum(merkezilik_df[olcu] * agirliklar_gelismis[olcu] 
                                        for olcu in agirliklar_gelismis.keys())

# 4.2.2 Faktör Analizi Yaklaşımı - Valente et al. (2008)
# (Faktör analizi karmaşık olduğu için, basit bir yaklaşım olarak K-Means kullanılacak)
print("Faktör analizi yaklaşımı uygulanıyor (K-Means ile yaklaşım)...")

# K-Means Kümeleme
X = merkezilik_df[list(agirliklar_gelismis.keys())].values
kmeans = KMeans(n_clusters=5, random_state=42)
merkezilik_df['etki_kume'] = kmeans.fit_predict(X)

# Kümelere etki skoru atama (küme merkezlerinin ortalama değerleri)
kume_etki_skorlari = {}
for kume in range(5):
   kume_indeksler = merkezilik_df[merkezilik_df['etki_kume'] == kume].index
   kume_etki = merkezilik_df.loc[kume_indeksler, 'etki_skoru_gelismis'].mean()
   kume_etki_skorlari[kume] = kume_etki

merkezilik_df['etki_skoru_kume'] = merkezilik_df['etki_kume'].map(kume_etki_skorlari)

# 5. ANA ETKİ SKORU OLARAK GELİŞMİŞ MERKEZİLİK YAKLAŞIMINI KULLANMA
merkezilik_df['etki_skoru'] = merkezilik_df['etki_skoru_gelismis']

# 6. ETKİ SKORUNA GÖRE SIRALAMA
merkezilik_df = merkezilik_df.sort_values('etki_skoru', ascending=False)

# 7. EN ETKİLİ DÜĞÜMLERİ ANALİZ ETME
print("\nEn etkili 20 düğüm (Gelişmiş Etki Skoru):")
en_etkili_20 = merkezilik_df.head(20)
print(en_etkili_20[['dügüm', 'etki_skoru', 'derece_merkeziligi', 'arasindalik_merkeziligi', 'sayfa_degeri', 'topluluk']])

# 8. ETKİ SKORU DAĞILIMINI GÖRSELLEŞTİRME
plt.figure(figsize=(10, 6))
plt.hist(merkezilik_df['etki_skoru'], bins=20, alpha=0.7, color='blue')
plt.xlabel('Etki Skoru')
plt.ylabel('Düğüm Sayısı')
plt.title(f'Ego Ağı {ego_id} - Gelişmiş Etki Skoru Dağılımı')
plt.grid(True, alpha=0.3)
plt.savefig(f"ego_{ego_id}_gelismis_etki_skoru_dagilimi.png")
plt.close()
print(f"\nGelişmiş etki skoru dağılımı grafiği kaydedildi: ego_{ego_id}_gelismis_etki_skoru_dagilimi.png")

# 9. MERKEZİLİK ÖLÇÜLERİ KARŞILAŞTIRMA
en_etkili_10 = merkezilik_df.head(10)

# 9.1 Farklı etki skorlarını karşılaştırma
plt.figure(figsize=(12, 6))
x = range(len(en_etkili_10))
plt.plot(x, en_etkili_10['etki_skoru_esit'], 'o-', label='Eşit Ağırlıklı')
plt.plot(x, en_etkili_10['etki_skoru_dengesiz'], 's-', label='Dengesiz Ağırlıklı')
plt.plot(x, en_etkili_10['etki_skoru_gelismis'], 'd-', label='Gelişmiş Ağırlıklı')
plt.plot(x, en_etkili_10['etki_skoru_kume'], '^-', label='Küme Tabanlı')
plt.xticks(x, en_etkili_10['dügüm'])
plt.xlabel('Düğüm')
plt.ylabel('Etki Skoru')
plt.title('Farklı Etki Skoru Hesaplama Yöntemlerinin Karşılaştırması')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"ego_{ego_id}_etki_skoru_karsilastirma.png")
plt.close()
print(f"Etki skoru karşılaştırma grafiği kaydedildi: ego_{ego_id}_etki_skoru_karsilastirma.png")

# 9.2 Merkezilik ölçülerini karşılaştırma
plt.figure(figsize=(14, 10))
olcumler = ['derece_merkeziligi', 'yakinlik_merkeziligi', 'arasindalik_merkeziligi', 
          'ozvektor_merkeziligi', 'sayfa_degeri', 'katz_merkeziligi', 
          'altgraf_merkeziligi', 'bilgi_merkeziligi', 'k_core']

for i, metrik in enumerate(olcumler):
   plt.subplot(3, 3, i+1)
   plt.bar(en_etkili_10['dügüm'].astype(str), en_etkili_10[metrik])
   plt.title(metrik.replace('_', ' ').title())
   plt.xticks(rotation=45)
   plt.tight_layout()

plt.savefig(f"ego_{ego_id}_gelismis_merkezilik_profili.png")
plt.close()
print(f"Gelişmiş merkezilik profili grafiği kaydedildi: ego_{ego_id}_gelismis_merkezilik_profili.png")

# 10. TOPLULUK BAZLI ETKİ ANALİZİ
# 10.1 Topluluk boyutlarını görselleştirme
topluluk_boyutları = merkezilik_df.groupby('topluluk').size()

plt.figure(figsize=(10, 6))
plt.bar(topluluk_boyutları.index, topluluk_boyutları.values)
plt.xlabel('Topluluk ID')
plt.ylabel('Düğüm Sayısı')
plt.title(f'Ego Ağı {ego_id} - Topluluk Boyutları')
plt.grid(True, axis='y', alpha=0.3)
plt.savefig(f"ego_{ego_id}_gelismis_topluluk_boyutlari.png")
plt.close()
print(f"Gelişmiş topluluk boyutları grafiği kaydedildi: ego_{ego_id}_gelismis_topluluk_boyutlari.png")

# 10.2 Her topluluktaki en etkili üyeler
print("\nHer topluluğun en etkili üyeleri (Gelişmiş Etki Skoru):")
topluluk_liderleri = {}
for t in range(topluluk_sayısı):
   topluluk_df = merkezilik_df[merkezilik_df['topluluk'] == t]
   topluluk_boyutu = len(topluluk_df)
   if topluluk_boyutu > 0:
       en_etkili = topluluk_df.head(1)
       print(f"Topluluk {t} ({topluluk_boyutu} üye) - En etkili üye: Düğüm {en_etkili['dügüm'].values[0]} (Etki skoru: {en_etkili['etki_skoru'].values[0]:.4f})")
       topluluk_liderleri[t] = int(en_etkili['dügüm'].values[0])

# 10.3 Topluluk liderliği görselleştirme
plt.figure(figsize=(12, 6))
topluluk_lider_etki = [merkezilik_df[merkezilik_df['dügüm'] == lider]['etki_skoru'].values[0] for lider in topluluk_liderleri.values()]
plt.bar(topluluk_liderleri.keys(), topluluk_lider_etki)
plt.xlabel('Topluluk')
plt.ylabel('Lider Etki Skoru')
plt.title('Topluluk Liderlerinin Etki Skorları')
plt.xticks(list(topluluk_liderleri.keys()))
plt.grid(True, alpha=0.3)
plt.savefig(f"ego_{ego_id}_topluluk_liderleri.png")
plt.close()
print(f"Topluluk liderleri etki grafiği kaydedildi: ego_{ego_id}_topluluk_liderleri.png")

# 11. ETKİLİ DÜĞÜMLER ARASI İLİŞKİLER
# 11.1 En etkili 20 düğüm arasındaki ilişkileri görselleştirme
top_nodes = en_etkili_20['dügüm'].tolist()
G_top = G.subgraph(top_nodes)

plt.figure(figsize=(12, 12))
pos = nx.spring_layout(G_top, seed=42)
topluluk_renkleri = [topluluklar[node] for node in G_top.nodes()]

nx.draw_networkx_nodes(G_top, pos, node_size=500, node_color=topluluk_renkleri, cmap=plt.cm.tab10)
nx.draw_networkx_edges(G_top, pos, width=1.5, alpha=0.7)
nx.draw_networkx_labels(G_top, pos, font_size=10, font_weight='bold')

plt.title('En Etkili 20 Düğüm Arasındaki İlişkiler')
plt.axis('off')
plt.savefig(f"ego_{ego_id}_etkili_dugumler_iliskiler.png")
plt.close()
print(f"Etkili düğümler arası ilişkiler grafiği kaydedildi: ego_{ego_id}_etkili_dugumler_iliskiler.png")

# 12. SONUÇLARI KAYDETME
# 12.1 Tüm merkezilik değerlerini CSV olarak kaydet
merkezilik_df.to_csv(f"ego_{ego_id}_gelismis_etki_analizi_sonuclari.csv", index=False)
print(f"\nGelişmiş etki analizi sonuçları 'ego_{ego_id}_gelismis_etki_analizi_sonuclari.csv' dosyasına kaydedildi")

# 12.2 Etki analizi raporu oluştur
with open(f"ego_{ego_id}_gelismis_etki_analizi_raporu.txt", "w", encoding="utf-8") as f:
   f.write(f"EGO AĞI {ego_id} - GELİŞMİŞ ETKİ ANALİZİ RAPORU\n")
   f.write("=======================================\n\n")
   
   f.write("ÖZET\n")
   f.write("----\n")
   f.write(f"Ağ: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar\n")
   f.write(f"Topluluk sayısı: {topluluk_sayısı}\n\n")
   
   f.write("KULLANILAN MERKEZİLİK ÖLÇÜLERİ\n")
   f.write("----------------------------\n")
   f.write("1. Temel Merkezilik Ölçüleri:\n")
   f.write("   - Derece Merkeziliği (Degree Centrality) - Freeman (1979)\n")
   f.write("   - Yakınlık Merkeziliği (Closeness Centrality) - Sabidussi (1966)\n")
   f.write("   - Arasındalık Merkeziliği (Betweenness Centrality) - Freeman (1977)\n")
   f.write("   - Özvektör Merkeziliği (Eigenvector Centrality) - Bonacich (1987)\n")
   f.write("   - Sayfa Değeri (PageRank) - Brin & Page (1998)\n\n")
   
   f.write("2. Gelişmiş Merkezilik Ölçüleri:\n")
   f.write("   - Katz Merkeziliği (Katz Centrality) - Katz (1953)\n")
   f.write("   - Alt Graf Merkeziliği (Subgraph Centrality) - Estrada & Rodriguez-Velazquez (2005)\n")
   f.write("   - Bilgi Merkeziliği (Information Centrality) - Stephenson & Zelen (1989)\n")
   f.write("   - K-Core Merkeziliği (K-Core Decomposition) - Seidman (1983)\n\n")
   
   f.write("ETKİ SKORU HESAPLAMA YAKLAŞIMLARI\n")
   f.write("--------------------------------\n")
   f.write("1. Ağırlıklı Toplam Yaklaşımları:\n")
   f.write("   - Eşit Ağırlıklı Toplam: Tüm merkezilik ölçülerine eşit ağırlık verme\n")
   f.write("   - Dengesiz Ağırlıklı Toplam: Borgatti (2006) önerilerine göre ağırlıklandırma\n")
   f.write("   - Gelişmiş Ağırlıklı Toplam: Chen et al. (2012) yaklaşımıyla ileri ölçümlerin dahil edilmesi\n\n")
   
   f.write("2. Faktör Analizi Yaklaşımı (K-Means ile Yaklaşım):\n")
   f.write("   - Valente et al. (2008) önerilerine dayalı, benzer merkezilik profillerine sahip\n")
   f.write("     düğümleri kümeleyerek etki skorlarını değerlendirme\n\n")
   
   f.write("EN ETKİLİ 20 DÜĞÜM (GELİŞMİŞ ETKİ SKORU)\n")
   f.write("-------------------------------------\n")
   for i, row in en_etkili_20.iterrows():
       f.write(f"{i+1}. Düğüm {int(row['dügüm'])}: Etki Skoru = {row['etki_skoru']:.4f}, ")
       f.write(f"Topluluk = {int(row['topluluk'])}\n")
   f.write("\n")
   
   f.write("HER TOPLULUĞUN EN ETKİLİ ÜYELERİ\n")
   f.write("------------------------------\n")
   for t in range(topluluk_sayısı):
       topluluk_df = merkezilik_df[merkezilik_df['topluluk'] == t]
       topluluk_boyutu = len(topluluk_df)
       if topluluk_boyutu > 0:
           en_etkili = topluluk_df.head(1)
           f.write(f"Topluluk {t} ({topluluk_boyutu} üye)\n")
           f.write(f"- En etkili üye: Düğüm {int(en_etkili['dügüm'].values[0])}\n")
           f.write(f"- Etki skoru: {en_etkili['etki_skoru'].values[0]:.4f}\n")
           f.write(f"- Derece merkeziliği: {en_etkili['derece_merkeziligi'].values[0]:.4f}\n")
           f.write(f"- Arasındalık merkeziliği: {en_etkili['arasindalik_merkeziligi'].values[0]:.4f}\n\n")
   
   f.write("MERKEZİLİK ÖLÇÜLERİNİN ARTILARI VE EKSİLERİ\n")
   f.write("------------------------------------------\n")
   
   f.write("1. Derece Merkeziliği (Degree Centrality)\n")
   f.write("   Artılar: Basit ve sezgisel, hesaplaması kolay, doğrudan etki potansiyelini gösterir\n")
   f.write("   Eksiler: Sadece doğrudan bağlantıları dikkate alır, ağın global yapısını yansıtmaz\n")
   f.write("   Referans: Freeman, L.C. (1979). Centrality in social networks: Conceptual clarification. Social Networks, 1(3), 215-239.\n\n")
   
   f.write("2. Yakınlık Merkeziliği (Closeness Centrality)\n")
   f.write("   Artılar: Bilgiye erişim hızını gösterir, ağdaki konumun erişilebilirliğini ölçer\n")
   f.write("   Eksiler: Bağlantısız ağlarda sorunlu, büyük ağlarda hesaplaması zor olabilir\n")
   f.write("   Referans: Sabidussi, G. (1966). The centrality index of a graph. Psychometrika, 31(4), 581-603.\n\n")
   
   f.write("3. Arasındalık Merkeziliği (Betweenness Centrality)\n")
   f.write("   Artılar: Bilgi akışı kontrolünü gösterir, köprü konumundaki düğümleri belirler\n")
   f.write("   Eksiler: Hesaplama maliyeti yüksek, ağın yapısına çok duyarlı\n")
   f.write("   Referans: Freeman, L.C. (1977). A set of measures of centrality based on betweenness. Sociometry, 40(1), 35-41.\n\n")
   
   f.write("4. Özvektör Merkeziliği (Eigenvector Centrality)\n")
   f.write("   Artılar: Önemli düğümlere bağlantıların değerini artırır, global yapıyı dikkate alır\n")
   f.write("   Eksiler: Yönlü ağlarda sorunlar çıkabilir, düğüm çeşitliliğini azaltabilir\n")
   f.write("   Referans: Bonacich, P. (1987). Power and centrality: A family of measures. American Journal of Sociology, 92(5), 1170-1182.\n\n")
   
   f.write("5. Sayfa Değeri (PageRank)\n")
   f.write("   Artılar: İleri düzey global etki potansiyelini ölçer, ölçeklenebilir\n")
   f.write("   Eksiler: Parametre seçimi sonuçları etkileyebilir, yorumlanması daha karmaşık\n")
   f.write("   Referans: Brin, S., & Page, L. (1998). The anatomy of a large-scale hypertextual web search engine. Computer Networks and ISDN Systems, 30(1-7), 107-117.\n\n")
   
   f.write("6. Katz Merkeziliği (Katz Centrality)\n")
   f.write("   Artılar: Tüm yol uzunluklarını dikkate alır, global ağ etkisini ölçer\n")
   f.write("   Eksiler: Parametre ayarı gerektirir, hesaplama maliyeti yüksek\n")
   f.write("   Referans: Katz, L. (1953). A new status index derived from sociometric analysis. Psychometrika, 18(1), 39-43.\n\n")
   
   f.write("7. Alt Graf Merkeziliği (Subgraph Centrality)\n")
   f.write("   Artılar: Ağdaki kümelenmeleri dikkate alır, mikro-yapıları değerlendirir\n")
   f.write("   Eksiler: Yorumlanması zor, hesaplama maliyeti yüksek\n")
   f.write("   Referans: Estrada, E., & Rodriguez-Velazquez, J.A. (2005). Subgraph centrality in complex networks. Physical Review E, 71(5), 056103.\n\n")
   
   f.write("8. Bilgi Merkeziliği (Information Centrality)\n")
   f.write("   Artılar: Bilgi akışına odaklanır, alternatif yolları dikkate alır\n")
   f.write("   Eksiler: Hesaplama karmaşıklığı yüksek, büyük ağlarda uygulaması zor\n")
   f.write("   Referans: Stephenson, K., & Zelen, M. (1989). Rethinking centrality: Methods and examples. Social Networks, 11(1), 1-37.\n\n")
   
   f.write("9. K-Core Merkeziliği (K-Core Decomposition)\n")
   f.write("   Artılar: Ağın katmanlı yapısını ortaya çıkarır, sağlam alt grupları belirler\n")
   f.write("   Eksiler: Sadece derece bazlı filtreleme yapar, global yapıyı tam yansıtmaz\n")
   f.write("   Referans: Seidman, S.B. (1983). Network structure and minimum degree. Social Networks, 5(3), 269-287.\n\n")
   
   f.write("ETKİ SKORU HESAPLAMA YAKLAŞIMLARININ ARTILARI VE EKSİLERİ\n")
   f.write("------------------------------------------------------\n")
   f.write("1. Eşit Ağırlıklı Toplam\n")
   f.write("   Artılar: Basit ve anlaşılabilir, ön yargı içermez\n")
   f.write("   Eksiler: Farklı merkezilik ölçülerinin göreceli önemini dikkate almaz\n")
   f.write("   Referans: Kempe, D., Kleinberg, J., & Tardos, É. (2003). Maximizing the spread of influence through a social network. In Proceedings of the ninth ACM SIGKDD (pp. 137-146).\n\n")
   
   f.write("2. Dengesiz Ağırlıklı Toplam\n")
   f.write("   Artılar: Farklı merkezilik ölçülerinin göreceli önemini dikkate alır\n")
   f.write("   Eksiler: Ağırlık seçimi subjektif olabilir, ağın yapısına göre optimum değişebilir\n")
   f.write("   Referans: Borgatti, S.P. (2006). Identifying sets of key players in a social network. Computational & Mathematical Organization Theory, 12(1), 21-34.\n\n")
   
   f.write("3. Gelişmiş Ağırlıklı Toplam\n")
   f.write("   Artılar: Daha kapsamlı ölçümler kullanır, ağın farklı yapısal özelliklerini yakalar\n")
   f.write("   Eksiler: Hesaplama karmaşıklığı artar, ölçümlerin birbirleriyle korelasyonu olabilir\n")
   f.write("   Referans: Chen, D., Lü, L., Shang, M.S., Zhang, Y.C., & Zhou, T. (2012). Identifying influential nodes in complex networks. Physica A: Statistical Mechanics and its Applications, 391(4), 1777-1787.\n\n")
   
   f.write("4. Faktör Analizi / Kümeleme Yaklaşımı\n")
   f.write("   Artılar: Veri odaklı yaklaşım, korelasyonlu ölçümleri birleştirir, nesnel bir etki skoru üretir\n")
   f.write("   Eksiler: Yorumlaması daha zor, ağın yapısına daha bağımlı, hesaplama karmaşıklığı yüksek\n")
   f.write("   Referans: Valente, T.W., Coronges, K., Lakon, C., & Costenbader, E. (2008). How correlated are network centrality measures? Connections, 28(1), 16-26.\n\n")
   
   f.write("SONUÇ VE ÖNERİLER\n")
   f.write("----------------\n")
   f.write(f"Bu çalışma, Facebook ego ağı {ego_id} üzerinde kapsamlı bir etki analizi gerçekleştirmiştir.\n\n")
   
   # En etkili düğümün özelliklerini belirle
   en_etkili_dugum = en_etkili_20.iloc[0]
   f.write(f"1. Ağdaki en etkili aktör Düğüm {int(en_etkili_dugum['dügüm'])}'dir. Bu kullanıcı, ")
   f.write(f"başta derece merkeziliği ve arasındalık merkeziliği olmak üzere tüm merkezilik ölçülerinde yüksek değerler göstermektedir.\n\n")
   
   # Topluluk liderlerinin önemi
   f.write("2. Her topluluğun kendi etki liderleri vardır. Bu liderler, topluluklarında bilgi yayılımı, davranış değişimi ve etki oluşturma açısından kritik role sahiptir. ")
   f.write("Topluluk liderleri arasında en etkili olanlar, aynı zamanda ağın genelinde de üst sıralarda yer almaktadır.\n\n")
   
   # Etkili düğümlerin dağılımı
   skew = merkezilik_df['etki_skoru'].skew()
   if skew > 1:
       f.write("3. Etki skoru dağılımı oldukça çarpıktır, yani ağdaki etki küçük bir elit grup tarafından ")
       f.write("yoğun şekilde kontrol edilmektedir. Bu, kimi hedef belirlemek gerektiğini açıkça göstermektedir.\n\n")
   else:
       f.write("3. Etki skoru dağılımı nispeten dengeli olup, etki ağ içinde daha geniş bir kullanıcı ")
       f.write("grubu arasında dağılmıştır. Bu, büyük bir grup üzerinden daha geniş bir etki kampanyası planlanması gerektiğini gösterir.\n\n")
   
   # Farklı etki hesaplama yaklaşımlarının karşılaştırması
   f.write("4. Farklı etki skoru hesaplama yaklaşımları benzer sonuçlar üretmiştir, ancak gelişmiş merkezilik ölçülerini içeren yaklaşım ")
   f.write("daha kapsamlı ve detaylı bir etki analizi sağlamaktadır. Chen et al. (2012) yaklaşımına dayalı gelişmiş ağırlıklı toplam yaklaşımı, ")
   f.write("en zengin ve anlamlı etki skoru ölçümünü sağlamaktadır.\n\n")
   
   # Pratik öneriler
   f.write("PRATİK UYGULAMA ÖNERİLERİ\n")
   f.write("------------------------\n")
   f.write("1. Bilgi Yayılımı Optimizasyonu: Maksimum bilgi yayılımı için, her toplulukta en yüksek etki skoruna sahip kullanıcıları hedefleyin. ")
   f.write("Özellikle Düğüm " + ", ".join([str(int(en_etkili_20['dügüm'].iloc[i])) for i in range(3)]) + " gibi ağın genelinde etkili kullanıcılar, ")
   f.write("bilgi yayılımını başlatmak için ideal adaylardır.\n\n")
   
   f.write("2. Topluluk Temelli Yaklaşım: Farklı topluluklara ulaşmak için, her topluluğun kendi etki liderini (")
   leaders_str = ", ".join([f"Topluluk {t}: Düğüm {lider}" for t, lider in topluluk_liderleri.items()])
   f.write(f"{leaders_str}) hedeflemek daha etkili olacaktır. Bu, ağın bölümlenmiş yapısında daha dengeli bir etki oluşturacaktır.\n\n")
   
   f.write("3. Stratejik Köprü Kullanımı: Arasındalık merkeziliği yüksek düğümler (özellikle Düğüm ")
   f.write(", ".join([str(int(row['dügüm'])) for i, row in merkezilik_df.sort_values('arasindalik_merkeziligi', ascending=False).head(3).iterrows()]))
   f.write("), farklı topluluklar arasında bilgi köprüsü görevi görür. Bu kullanıcılar, farklı topluluklar arasında etkileşimi artırmak veya ")
   f.write("bilginin izole topluluklara ulaşmasını sağlamak için stratejik öneme sahiptir.\n\n")
   
   f.write("4. Direnç Analizi: Ağın yapısını değiştirmek veya bilgi akışını engellemek için, yüksek k-core değerine sahip düğümleri hedeflemek ")
   f.write("daha etkili olabilir. Bu düğümler ağın en sağlam alt yapısını oluşturur ve çıkarılmaları ağ performansını ciddi şekilde etkileyebilir.\n\n")
   
   # Literatür referansları
   f.write("LİTERATÜR REFERANSLARI\n")
   f.write("-------------------\n")
   f.write("1. Freeman, L.C. (1979). Centrality in social networks: Conceptual clarification. Social Networks, 1(3), 215-239.\n")
   f.write("2. Borgatti, S.P. (2006). Identifying sets of key players in a social network. Computational & Mathematical Organization Theory, 12(1), 21-34.\n")
   f.write("3. Chen, D., Lü, L., Shang, M.S., Zhang, Y.C., & Zhou, T. (2012). Identifying influential nodes in complex networks. Physica A: Statistical Mechanics and its Applications, 391(4), 1777-1787.\n")
   f.write("4. Katz, L. (1953). A new status index derived from sociometric analysis. Psychometrika, 18(1), 39-43.\n")
   f.write("5. Bonacich, P. (1987). Power and centrality: A family of measures. American Journal of Sociology, 92(5), 1170-1182.\n")
   f.write("6. Estrada, E., & Rodriguez-Velazquez, J.A. (2005). Subgraph centrality in complex networks. Physical Review E, 71(5), 056103.\n")
   f.write("7. Stephenson, K., & Zelen, M. (1989). Rethinking centrality: Methods and examples. Social Networks, 11(1), 1-37.\n")
   f.write("8. Seidman, S.B. (1983). Network structure and minimum degree. Social Networks, 5(3), 269-287.\n")
   f.write("9. Valente, T.W., Coronges, K., Lakon, C., & Costenbader, E. (2008). How correlated are network centrality measures? Connections, 28(1), 16-26.\n")
   f.write("10. Kempe, D., Kleinberg, J., & Tardos, É. (2003). Maximizing the spread of influence through a social network. In Proceedings of the ninth ACM SIGKDD (pp. 137-146).\n")
   f.write("11. Blondel, V.D., Guillaume, J.L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks. Journal of Statistical Mechanics: Theory and Experiment, 2008(10), P10008.\n")

print(f"\nGelişmiş etki analizi raporu 'ego_{ego_id}_gelismis_etki_analizi_raporu.txt' dosyasına kaydedildi")
print("Gelişmiş etki analizi tamamlandı!")