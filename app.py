import streamlit as st
import pandas as pd
from analysis import analyse_reviews,generate_insights, detect_review_column
st.set_page_config(
      page_title="ReviewSignal",
      page_icon="📊",
      layout="wide",
)
st.title("📊 ReviewSignal")
st.markdown("### AI-Powered Customer Review Analytics")
st.markdown( "Turn customer feedback into meaningful insights using "
    "machine learning, sentiment analysis and AI.")
st.caption("Upload • Analyse • Understand")    
st.divider()
st.subheader("📁 Upload customer Reviews")
st.write("Upload a CSV file containing your customer reviews.")
uploaded_file=st.file_uploader("Choose your csv file", type=["csv"])
if uploaded_file is not None:
    try:
        data=pd.read_csv(uploaded_file,engine="python")
    except Exception:
        st.error("Invalid CSV file.Please upload a properly formatted csv")    
        st.stop()  
    columns = data.columns.tolist()
    sample_data = data.head(3).to_dict()
    review_column = detect_review_column(columns, sample_data)

    if review_column =="Error":
         st.error("Review column detection failed.Please try again.")
         st.stop()
    if review_column not in data.columns:
        st.error("Review column not found!")
        st.stop()
    data = data[[review_column]].rename(columns={review_column: "review"})    
    data=data.dropna(subset=["review"])  
    if data.empty:
            st.error("the uploaded CSV file is empty")
            st.stop()
    reviews=data["review"].tolist()  
    if len(reviews) < 3:
       st.error("Please upload a CSV containing at least 3 customer reviews.")
       st.stop()
    st.success("CSV file uploaded sucessfully!")
    with st.expander("📄Preview Uploaded Reviews "):
       st.dataframe(data,width="stretch")

    try:
     with st.spinner("Analysing customer reviews..."):
           final_results,groups,topics=analyse_reviews(reviews)
    except Exception:
          st.error("Review analysis failed. Please try again.")
          st.stop()       
    st.divider()       
    st.subheader("📊 Sentiment Analysis Results")
    table=(pd.DataFrame(final_results))
    table["cluster"]=groups
    table["topics"]=[topics[i] for i in groups]
    st.dataframe(table,hide_index=True,width="stretch")
    st.download_button("⬇️ Download Analysis Results",data=table.to_csv(index=False),file_name="reviewsignal_results.csv", mime="text/csv",on_click="ignore")
    counts=pd.DataFrame(final_results)["sentiment"].value_counts()
    st.subheader("Customer Review Summary")
    total=len(reviews)
    positive=counts.get("positive",0)
    negative = counts.get("negative", 0)
    neutral = counts.get("neutral", 0)
    col1,col2=st.columns(2)
    with col1:
         with st.container(border=True):
             st.metric("📊 Total Reviews",total)
    with col2:
        with st.container(border=True):
             st.metric("🟢 Positive Reviews", positive)
    col3,col4=st.columns(2)
    with col3:
         with st.container(border=True):
            st.metric("🔴 Negative Reviews", negative)
    with col4:
         with st.container(border=True):
            st.metric("⚪ Neutral Reviews", neutral)
    st.subheader("📈 Sentiments overview")
    st.bar_chart(counts,color="#6366F1", horizontal=True)   
    st.divider()
    st.subheader("🤖 AI Insights")
    st.caption("Key findings from your customer reviews")
    insights=generate_insights(reviews)
    insights = insights.replace("<br>", "").replace("<br/>", "").replace("<br />", "")
    with st.container(border=True):
         st.markdown(insights)
st.divider()
st.caption("© 2026 ReviewSignal | AI-Powered Customer Review Analytics")         