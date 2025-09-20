# 🎬 Movie Recommendation System  

## 📌 Overview  
This project is a **content-based movie recommendation system**.  
It recommends movies similar to a given movie using **TF-IDF vectorization** and **cosine similarity** based on genre and description.  

## 🛠️ Tools  
- Python  
- Pandas  
- Scikit-learn  

## 📂 Structure  
MovieRecommendation/
│── scripts/
│ └── Main.py
│── README.md
│── requirements.txt

bash
Copy code

## ▶️ Run  
```bash
git clone https://github.com/YourUsername/CodeAlpha_MovieRecommendation.git
cd CodeAlpha_MovieRecommendation
pip install -r requirements.txt
python scripts/Main.py
✅ Example Output
bash
Copy code
🎬 Movies in database:
['The Shawshank Redemption', 'The Godfather', 'The Dark Knight', 'Pulp Fiction', 
 'The Lord of the Rings', 'Forrest Gump', 'Inception', 'Fight Club', 'Interstellar', 'The Matrix']

✅ Recommended movies for 'Inception':
['Interstellar', 'The Matrix', 'The Dark Knight', 'Fight Club', 'The Lord of the Rings']


