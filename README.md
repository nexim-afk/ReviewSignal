# ReviewSignal
🚀 **Live Demo:** https://reviewsignal-fmqjtpdvbne5vussddtezx.streamlit.app/

**AI-Powered Customer Review Analytics**

ReviewSignal is an AI-powered application that analyses customer reviews using machine learning, sentiment analysis, clustering and Google Gemini.

## Features

- Upload customer review datasets in CSV format.
- Automatically identify the customer review column.
- Analyse customer sentiment (Positive, Negative and Neutral).
- Group similar reviews using K-Means clustering.
- Generate AI-powered insights using Google Gemini.
- View sentiment summaries and visualisations.
- Download analysed results as a CSV file.

## Tech Stack

- Python
- Streamlit
- Hugging Face Transformers
- Scikit-learn
- TF-IDF Vectorization
- K-Means Clustering
- Google Gemini API
- Pandas

## Installation

1. Clone the repository:

   `git clone https://github.com/nexim-afk/ReviewSignal.git`

2. Navigate to the project folder:

   `cd ReviewSignal`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Create a `.env` file and add your Gemini API key:

   `GEMINI_API_KEY=your_api_key_here`

5. Run the application:

   `streamlit run app.py`

## Usage

1. Upload a CSV file containing customer reviews.
2. Let ReviewSignal analyse the reviews.
3. Explore sentiment results, clusters and AI-generated insights.
4. Download the analysed results.

## Screenshots

### Dashboard
![ReviewSignal Dashboard](reviewsignal_dashboard.png)

### AI Insights
![AI Insights](reviewsignal_insights.png)

## Limitations

- Gemini API usage is subject to token and rate limits.
- Large datasets may take longer to process.

## Author

Developed as an AI and Machine Learning project.
