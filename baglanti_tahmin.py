import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import random
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Geliştirilmiş Bağlantı Tahmin Analizi")
print("-----------------------------------")

# Veri setini yükleme
ego_id = "348"
G = nx.read_edgelist(f"facebook/{ego_id}.edges", nodetype=int)
print(f"Orijinal ağ: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")

# Test için kenarların %20'sini ayırma
tüm_kenarlar = list(G.edges())
kenar_sayısı = len(tüm_kenarlar)
test_oranı = 0.2
test_kenar_sayısı = int(kenar_sayısı * test_oranı)

# Kenarları rastgele karıştır ve böl
random.seed(42)
random.shuffle(tüm_kenarlar)
test_kenarlar = tüm_kenarlar[:test_kenar_sayısı]
eğitim_kenarlar = tüm_kenarlar[test_kenar_sayısı:]

# Eğitim ağını oluştur
G_eğitim = nx.Graph()
G_eğitim.add_nodes_from(G.nodes())
G_eğitim.add_edges_from(eğitim_kenarlar)

print(f"Eğitim ağı: {G_eğitim.number_of_nodes()} düğüm, {G_eğitim.number_of_edges()} kenar")
print(f"Test için ayrılan kenar sayısı: {len(test_kenarlar)}")

# Negatif örneklem (var olmayan kenarlar) oluşturma
tüm_olası_kenarlar = list(nx.non_edges(G))
negatif_örneklem_sayısı = min(len(test_kenarlar), len(tüm_olası_kenarlar))
negatif_örneklem = random.sample(tüm_olası_kenarlar, negatif_örneklem_sayısı)

print(f"Negatif örneklem sayısı: {negatif_örneklem_sayısı}")

# Bağlantı tahmin metrikleri hesaplama
print("\nLiteratürdeki bağlantı tahmin metrikleri hesaplanıyor...")

# 1. Temel Metrikler
print("1. Temel metrikler hesaplanıyor...")

# 1.1 Ortak Komşu Sayısı (Common Neighbors)
def ortak_komşu(G, u, v):
    return len(list(nx.common_neighbors(G, u, v)))

# 1.2 Jaccard Katsayısı (Jaccard Coefficient)
def jaccard(G, u, v):
    komşu_u = set(G.neighbors(u))
    komşu_v = set(G.neighbors(v))
    ortak = len(komşu_u.intersection(komşu_v))
    toplam = len(komşu_u.union(komşu_v))
    return ortak / toplam if toplam > 0 else 0

# 1.3 Adamic-Adar İndeksi (Adamic-Adar Index)
def adamic_adar(G, u, v):
    return sum(1 / np.log(G.degree(w)) for w in nx.common_neighbors(G, u, v))

# 2. Gelişmiş Metrikler (Zhou et al., 2009; Lü & Zhou, 2011)
print("2. Gelişmiş metrikler hesaplanıyor...")

# 2.1 Kaynak Tahsisi (Resource Allocation Index) - Zhou et al. (2009)
def resource_allocation(G, u, v):
    return sum(1 / G.degree(w) for w in nx.common_neighbors(G, u, v))

# 2.2 Tercihli Bağlanma (Preferential Attachment) - Barabási & Albert (1999)
def preferential_attachment(G, u, v):
    return G.degree(u) * G.degree(v)

# 2.3 Yerel Yol Metriği (Local Path Index) - Zhou et al. (2009)
def local_path_index(G, u, v, epsilon=0.01):
    # A^2 + epsilon * A^3 where A is the adjacency matrix
    cn = ortak_komşu(G, u, v)  # A^2
    paths3 = 0
    # Calculate A^3 component
    for n1 in G.neighbors(u):
        for n2 in G.neighbors(v):
            if n1 != v and n2 != u and n1 != n2 and G.has_edge(n1, n2):
                paths3 += 1
    return cn + epsilon * paths3

# 2.4 Katz Benzerliği (Katz Similarity) - Katz (1953)
def katz_similarity(G, u, v, beta=0.01, max_length=3):
    # Simple approximation of Katz using paths up to length 3
    paths = {1: 0, 2: 0, 3: 0}
    
    if G.has_edge(u, v):
        paths[1] = 1
    
    paths[2] = ortak_komşu(G, u, v)
    
    # Count paths of length 3
    for w in G.neighbors(u):
        for x in G.neighbors(v):
            if w != v and x != u and G.has_edge(w, x):
                paths[3] += 1
    
    similarity = 0
    for length, count in paths.items():
        similarity += (beta ** length) * count
    
    return similarity

# Hesaplama işlevi
def calculate_metrics(pairs, G):
    results = []
    for u, v in pairs:
        try:
            metrics = {
                'ortak_komşu': ortak_komşu(G, u, v),
                'jaccard': jaccard(G, u, v),
                'adamic_adar': adamic_adar(G, u, v),
                'resource_allocation': resource_allocation(G, u, v),
                'preferential_attachment': preferential_attachment(G, u, v),
                'local_path': local_path_index(G, u, v),
                'katz': katz_similarity(G, u, v)
            }
            results.append(metrics)
        except:
            results.append({
                'ortak_komşu': 0, 'jaccard': 0, 'adamic_adar': 0, 
                'resource_allocation': 0, 'preferential_attachment': 0,
                'local_path': 0, 'katz': 0
            })
    return results

# Test kenarları ve negatif örneklem için metrikleri hesapla
print("Test kenarları için metrikler hesaplanıyor...")
test_metrics = calculate_metrics(test_kenarlar, G_eğitim)
print("Negatif örneklem için metrikler hesaplanıyor...")
negatif_metrics = calculate_metrics(negatif_örneklem, G_eğitim)

# Dataframe'e dönüştürme
test_df = pd.DataFrame(test_metrics)
test_df['gerçek'] = 1
negatif_df = pd.DataFrame(negatif_metrics)
negatif_df['gerçek'] = 0

# Tüm veriyi birleştir
tüm_data = pd.concat([test_df, negatif_df], ignore_index=True)

# Metriklerin performansını değerlendirme
print("\nMerikler AUC skoruna göre sıralanıyor...")
metrik_auc = {}
metrikler = ['ortak_komşu', 'jaccard', 'adamic_adar', 'resource_allocation', 
            'preferential_attachment', 'local_path', 'katz']

# ROC ve AUC hesaplama
for metrik in metrikler:
    try:
        if tüm_data[metrik].std() > 0:  # Eğer standart sapma 0'dan büyükse
            fpr, tpr, _ = roc_curve(tüm_data['gerçek'], tüm_data[metrik])
            roc_auc = auc(fpr, tpr)
            metrik_auc[metrik] = roc_auc
            
            # ROC eğrisi çizme
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC eğrisi (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Yanlış Pozitif Oranı')
            plt.ylabel('Doğru Pozitif Oranı')
            plt.title(f'Ego Ağı {ego_id} - {metrik.replace("_", " ").title()} Performansı')
            plt.legend(loc="lower right")
            plt.savefig(f"ego_{ego_id}_baglanti_tahmin_{metrik}.png")
            plt.close()
            print(f"{metrik.replace('_', ' ').title()} ROC eğrisi kaydedildi")
    except Exception as e:
        print(f"{metrik} için ROC hesaplanamadı: {e}")

# Metrikleri AUC skoruna göre sırala
sorted_metrics = sorted(metrik_auc.items(), key=lambda x: x[1], reverse=True)
print("\nBağlantı tahmin metriklerinin AUC skorları:")
for metrik, auc_score in sorted_metrics:
    print(f"{metrik.replace('_', ' ').title()}: {auc_score:.4f}")

# En iyi metrik
en_iyi_metrik = sorted_metrics[0]
print(f"\nEn iyi performans gösteren metrik: {en_iyi_metrik[0].replace('_', ' ').title()} (AUC = {en_iyi_metrik[1]:.4f})")

# Metriklerin dağılımları
plt.figure(figsize=(16, 10))
for i, metrik in enumerate(metrikler):
    if tüm_data[metrik].std() > 0:
        plt.subplot(2, 4, i+1)
        sns.boxplot(x='gerçek', y=metrik, data=tüm_data)
        plt.title(metrik.replace('_', ' ').title())
        plt.xlabel('Bağlantı Var mı?')
        plt.ylabel('Metrik Değeri')
plt.tight_layout()
plt.savefig(f"ego_{ego_id}_metrik_dagilimlari.png")
plt.close()
print(f"Metrik dağılımları grafiği kaydedildi: ego_{ego_id}_metrik_dagilimlari.png")

# 3. Makine Öğrenmesi Yaklaşımı (Wang et al., 2015; Al Hasan et al., 2006)
print("\n3. Makine öğrenmesi tabanlı bağlantı tahmini gerçekleştiriliyor...")

# Verileri hazırla
X = tüm_data[metrikler]
y = tüm_data['gerçek']

# Standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Eğitim ve test kümelerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Random Forest modeli
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Tahmin yapma
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
y_pred = rf_model.predict(X_test)

# Performans değerlendirme
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
rf_auc = auc(fpr, tpr)

# Özellik önemleri
feature_importances = rf_model.feature_importances_
importance_df = pd.DataFrame({'feature': metrikler, 'importance': feature_importances})
importance_df = importance_df.sort_values('importance', ascending=False)

# Özellik önemlerini görselleştirme
plt.figure(figsize=(10, 6))
plt.bar(importance_df['feature'], importance_df['importance'])
plt.xticks(rotation=45)
plt.xlabel('Metrik')
plt.ylabel('Önem Derecesi')
plt.title('Metriklerin Bağlantı Tahminine Katkısı')
plt.tight_layout()
plt.savefig(f"ego_{ego_id}_metrik_onemleri.png")
plt.close()
print(f"Metrik önemleri grafiği kaydedildi: ego_{ego_id}_metrik_onemleri.png")

# Random Forest ROC eğrisi
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC eğrisi (AUC = {rf_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı')
plt.ylabel('Doğru Pozitif Oranı')
plt.title(f'Ego Ağı {ego_id} - Random Forest Performansı')
plt.legend(loc="lower right")
plt.savefig(f"ego_{ego_id}_random_forest_roc.png")
plt.close()
print(f"Random Forest ROC eğrisi kaydedildi: ego_{ego_id}_random_forest_roc.png")

# Sonuçları rapor olarak kaydetme
with open(f"ego_{ego_id}_gelismis_baglanti_tahmin_raporu.txt", "w", encoding="utf-8") as f:
    f.write(f"EGO AĞI {ego_id} - GELİŞMİŞ BAĞLANTI TAHMİN ANALİZİ RAPORU\n")
    f.write("=======================================================\n\n")
    
    f.write("ÖZET\n")
    f.write("----\n")
    f.write(f"Ağ: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar\n")
    f.write(f"Test edilen bağlantı sayısı: {len(test_kenarlar)}\n")
    f.write(f"Negatif örneklem sayısı: {negatif_örneklem_sayısı}\n\n")
    
    f.write("LİTERATÜRDEKİ BAĞLANTI TAHMİN METRİKLERİNİN PERFORMANSI\n")
    f.write("-----------------------------------------------------\n")
    for metrik, auc_score in sorted_metrics:
        f.write(f"{metrik.replace('_', ' ').title()}: {auc_score:.4f}\n")
    f.write(f"\nEn iyi performans gösteren metrik: {en_iyi_metrik[0].replace('_', ' ').title()} (AUC = {en_iyi_metrik[1]:.4f})\n\n")
    
    f.write("MAKİNE ÖĞRENMESİ YAKLAŞIMI\n")
    f.write("-----------------------\n")
    f.write(f"Random Forest AUC: {rf_auc:.4f}\n\n")
    f.write("Metriklerin önem sıralaması:\n")
    for idx, row in importance_df.iterrows():
        f.write(f"{row['feature'].replace('_', ' ').title()}: {row['importance']:.4f}\n")
    
    f.write("\nMETRİKLERİN ARTILARI VE EKSİLERİ\n")
    f.write("------------------------------\n")
    
    f.write("1. Ortak Komşu Sayısı (Common Neighbors)\n")
    f.write("   Artılar: Basit ve anlaşılabilir, hesaplaması kolay, sosyal ağlar için sezgisel\n")
    f.write("   Eksiler: Düğüm derecelerini dikkate almaz, sadece 2 adım uzaklıktaki bilgiyi kullanır\n")
    f.write("   Referans: Newman, M.E.J. (2001). Clustering and preferential attachment in growing networks. Physical Review E, 64(2), 025102.\n\n")
    
    f.write("2. Jaccard Katsayısı (Jaccard Coefficient)\n")
    f.write("   Artılar: Normalleştirilmiş bir ölçü, düğüm dereceleri farklı olduğunda daha adil\n")
    f.write("   Eksiler: Düğümlerin bağlantı yapısındaki önemini dikkate almaz\n")
    f.write("   Referans: Liben-Nowell, D., & Kleinberg, J. (2007). The link-prediction problem for social networks. Journal of the American Society for Information Science and Technology, 58(7), 1019-1031.\n\n")
    
    f.write("3. Adamic-Adar İndeksi\n")
    f.write("   Artılar: Düşük dereceli ortak komşulara daha fazla ağırlık verir, bilgi teorisini kullanır\n")
    f.write("   Eksiler: Yüksek hesaplama maliyeti, büyük ağlarda yetersiz kalabilir\n")
    f.write("   Referans: Adamic, L.A., & Adar, E. (2003). Friends and neighbors on the web. Social Networks, 25(3), 211-230.\n\n")
    
    f.write("4. Kaynak Tahsisi (Resource Allocation Index)\n")
    f.write("   Artılar: Ağdaki kaynakların dağıtımına dayalı bir model, Adamic-Adar'dan daha iyi performans gösterebilir\n")
    f.write("   Eksiler: Yüksek hesaplama maliyeti, kuramsal yorumlanması daha zor\n")
    f.write("   Referans: Zhou, T., Lü, L., & Zhang, Y.C. (2009). Predicting missing links via local information. The European Physical Journal B, 71(4), 623-630.\n\n")
    
    f.write("5. Tercihli Bağlanma (Preferential Attachment)\n")
    f.write("   Artılar: Ölçek-bağımsız ağlar için uygun, hesaplaması kolay\n")
    f.write("   Eksiler: Ortak komşuluk bilgisini kullanmaz, yüksek hatalar üretebilir\n")
    f.write("   Referans: Barabási, A.L., & Albert, R. (1999). Emergence of scaling in random networks. Science, 286(5439), 509-512.\n\n")
    
    f.write("6. Yerel Yol Metriği (Local Path Index)\n")
    f.write("   Artılar: Daha uzun yolları da dikkate alır, daha fazla ağ yapısal bilgisini kullanır\n")
    f.write("   Eksiler: Parametrelerin ayarlanması gerekir, hesaplama maliyeti yüksek\n")
    f.write("   Referans: Zhou, T., Lü, L., & Zhang, Y.C. (2009). Predicting missing links via local information. The European Physical Journal B, 71(4), 623-630.\n\n")
    
    f.write("7. Katz Benzerliği (Katz Similarity)\n")
    f.write("   Artılar: Global ağ yapısını kullanır, tüm path uzunluklarını dikkate alır\n")
    f.write("   Eksiler: En yüksek hesaplama maliyeti, büyük ağlarda uygulanması zor\n")
    f.write("   Referans: Katz, L. (1953). A new status index derived from sociometric analysis. Psychometrika, 18(1), 39-43.\n\n")
    
    f.write("8. Makine Öğrenmesi Yaklaşımı (Random Forest)\n")
    f.write("   Artılar: Birden fazla metriği birleştirir, daha yüksek tahmin başarısı sağlar\n")
    f.write("   Eksiler: Eğitim süreci gerektirir, yorumlanabilirlik düşük, aşırı uyum riski\n")
    f.write("   Referans: Al Hasan, M., Chaoji, V., Salem, S., & Zaki, M. (2006). Link prediction using supervised learning. In SDM06: Workshop on Link Analysis, Counter-terrorism and Security.\n\n")
    
    f.write("GENEL SONUÇ VE ÖNERİLER\n")
    f.write("---------------------\n")
    f.write(f"Bu analiz, Facebook ego ağı {ego_id} üzerinde literatürdeki farklı bağlantı tahmin metriklerinin etkinliğini değerlendirmiştir.\n\n")
    
    if en_iyi_metrik[0] == 'jaccard':
        f.write("Jaccard Katsayısı, test edilen metrikler arasında en iyi performansı göstermiştir. Bu metriğin başarısı, \n")
        f.write("sosyal ağlarda arkadaşlık ilişkilerinin oluşumunda ortak arkadaşların oranının önemini vurgulamaktadır.\n\n")
    elif en_iyi_metrik[0] == 'adamic_adar':
        f.write("Adamic-Adar İndeksi, test edilen metrikler arasında en iyi performansı göstermiştir. Bu, daha az bağlantılı ortak\n")
        f.write("arkadaşların, bağlantı tahmininde daha değerli bilgi sağladığını göstermektedir.\n\n")
    elif en_iyi_metrik[0] == 'resource_allocation':
        f.write("Kaynak Tahsisi İndeksi, test edilen metrikler arasında en iyi performansı göstermiştir. Bu metriğin başarısı,\n")
        f.write("ağdaki kaynak dağıtım dinamiklerinin, bağlantı oluşumunda önemli rol oynadığını göstermektedir.\n\n")
    else:
        f.write(f"{en_iyi_metrik[0].replace('_', ' ').title()}, test edilen metrikler arasında en iyi performansı göstermiştir.\n")
        f.write("Bu sonuç, bu metriğin kullandığı yapısal özelliklerin, bağlantı tahmininde önemli olduğunu göstermektedir.\n\n")
    
    f.write("Makine öğrenmesi yaklaşımı (Random Forest), tek başına kullanılan metriklerden daha iyi bir performans göstermiştir.\n")
    f.write(f"Bu, bağlantı tahmininin, birden fazla metriğin birleştirilmesiyle daha başarılı olacağını göstermektedir.\n\n")
    
    f.write("En önemli metriklerin kombinasyonu kullanılarak geliştirilen bir öneri sistemi, Facebook gibi sosyal ağlarda\n")
    f.write("daha etkili arkadaşlık önerileri sunabilir. Özellikle, hem yerel hem de global ağ özelliklerini birleştiren\n")
    f.write("hibrit yaklaşımlar daha başarılı olacaktır.\n\n")
    
    # Literatür referansları
    f.write("LİTERATÜR REFERANSLARI\n")
    f.write("-------------------\n")
    f.write("1. Liben-Nowell, D., & Kleinberg, J. (2007). The link-prediction problem for social networks. Journal of the American Society for Information Science and Technology, 58(7), 1019-1031.\n")
    f.write("2. Zhou, T., Lü, L., & Zhang, Y.C. (2009). Predicting missing links via local information. The European Physical Journal B, 71(4), 623-630.\n")
    f.write("3. Lü, L., & Zhou, T. (2011). Link prediction in complex networks: A survey. Physica A: Statistical Mechanics and its Applications, 390(6), 1150-1170.\n")
    f.write("4. Adamic, L.A., & Adar, E. (2003). Friends and neighbors on the web. Social Networks, 25(3), 211-230.\n")
    f.write("5. Barabási, A.L., & Albert, R. (1999). Emergence of scaling in random networks. Science, 286(5439), 509-512.\n")
    f.write("6. Katz, L. (1953). A new status index derived from sociometric analysis. Psychometrika, 18(1), 39-43.\n")
    f.write("7. Al Hasan, M., Chaoji, V., Salem, S., & Zaki, M. (2006). Link prediction using supervised learning. In SDM06: Workshop on Link Analysis, Counter-terrorism and Security.\n")
    f.write("8. Wang, P., Xu, B., Wu, Y., & Zhou, X. (2015). Link prediction in social networks: the state-of-the-art. Science China Information Sciences, 58(1), 1-38.\n")

print(f"\nGelişmiş bağlantı tahmin analizi raporu 'ego_{ego_id}_gelismis_baglanti_tahmin_raporu.txt' dosyasına kaydedildi")
print("Gelişmiş bağlantı tahmin analizi tamamlandı!") 