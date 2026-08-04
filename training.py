import json
import pickle
from sentence_transformers import SentenceTransformer

#modelin yüklenmesi
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

#intents.json'u oku
with open('intents.json', 'r', encoding='utf-8') as f:
    intents = json.load(f)

sentences = []
labels = []

for intent in intents['intents']:
    for pattern in intent['patterns']:
        sentences.append(pattern)
        labels.append(intent['tag'])

# Tüm cümleleri vektöre çevir
vectors = model.encode(sentences)

# Beyin dosyasını kaydet
brain = {
    'vectors': vectors,
    'sentences': sentences,
    'labels': labels,
    'intents': intents
}

with open('nova_brain.pkl', 'wb') as f:
    pickle.dump(brain, f)

print("nova_brain.pkl oluşturuldu.")