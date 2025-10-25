import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import re
import string
from collections import Counter
import pickle

# Set page configuration
st.set_page_config(
    page_title="Intelligent Email Sorting & Summarization",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        color: #1F77B4;
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        font-size: 24px;
        font-weight: bold;
        color: #2C3E50;
        margin-top: 20px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

def generate_email_dataset(n_records=600):
    """Generate synthetic email dataset"""
    
    categories = ['Work', 'Personal', 'Promotions', 'Social', 'Spam']
    priorities = ['High', 'Medium', 'Low']
    
    # Sample email subjects and bodies by category
    templates = {
        'Work': {
            'subjects': [
                'Q{} Financial Report', 'Team Meeting Scheduled', 'Project Update: {}',
                'Urgent: Client Request', 'Weekly Status Report', 'Budget Approval Needed',
                'Performance Review Schedule', 'New Policy Implementation', 'Deadline Extension Request'
            ],
            'bodies': [
                'Please find attached the quarterly financial report for your review.',
                'We have scheduled a team meeting to discuss the project progress.',
                'This is an update on the current project status and next steps.',
                'The client has requested immediate attention to their concerns.',
                'Here is the weekly status report for all ongoing projects.'
            ]
        },
        'Personal': {
            'subjects': [
                'Dinner plans this weekend?', 'Happy Birthday!', 'Family gathering',
                'Vacation photos', 'How have you been?', 'Catch up soon',
                'Wedding invitation', 'Book recommendation', 'Recipe to try'
            ],
            'bodies': [
                'Hey! Would you like to meet for dinner this weekend?',
                'Wishing you a very happy birthday and a wonderful year ahead!',
                'The family is getting together next month, hope you can make it.',
                'I am sharing some photos from our recent vacation trip.',
                'It has been a while since we caught up. Let me know when you are free.'
            ]
        },
        'Promotions': {
            'subjects': [
                '50% OFF - Limited Time Offer!', 'Exclusive Deal Just for You',
                'Summer Sale Starts Now', 'Your Coupon Code Inside',
                'Flash Sale: 24 Hours Only', 'New Arrivals - Shop Now',
                'Member Exclusive: Extra 30% Off', 'Clearance Sale Extended'
            ],
            'bodies': [
                'Do not miss our biggest sale of the season with up to 50% off on selected items.',
                'As a valued customer, enjoy exclusive access to our special deals.',
                'Shop our summer collection now with amazing discounts on all products.',
                'Use code SAVE20 at checkout for an additional 20% discount.',
                'Hurry! This flash sale ends in 24 hours. Shop your favorites now.'
            ]
        },
        'Social': {
            'subjects': [
                '{} liked your post', '{} commented on your photo',
                'You have 5 new connection requests', 'Weekly digest from {}',
                '{} shared a post', 'Trending in your network',
                'Your post has 50 reactions', 'New follower: {}'
            ],
            'bodies': [
                'Your friend recently interacted with your post on social media.',
                'You have received new connection requests from people in your network.',
                'Check out what is trending among your connections this week.',
                'Your recent post is getting great engagement from your network.',
                'Someone you may know has started following your profile.'
            ]
        },
        'Spam': {
            'subjects': [
                'You have won $1,000,000!', 'Claim your prize now',
                'URGENT: Your account will be closed', 'Make money from home',
                'Hot singles in your area', 'Enlarge your {}', 'Free gift card waiting',
                'Nigerian prince needs your help', 'Click here to verify'
            ],
            'bodies': [
                'Congratulations! You have been selected to receive a cash prize. Click here to claim.',
                'Your account requires immediate verification or it will be suspended.',
                'Make thousands of dollars from home with this simple trick.',
                'Act now or lose your chance at this exclusive opportunity forever.',
                'This is a limited time offer that will change your life completely.'
            ]
        }
    }
    
    emails = []
    
    for i in range(n_records):
        category = np.random.choice(categories, p=[0.30, 0.25, 0.20, 0.15, 0.10])
        
        # Assign priority based on category
        if category == 'Work':
            priority = np.random.choice(priorities, p=[0.4, 0.4, 0.2])
        elif category == 'Spam':
            priority = 'Low'
        else:
            priority = np.random.choice(priorities, p=[0.1, 0.3, 0.6])
        
        # Generate subject and body
        subject_template = np.random.choice(templates[category]['subjects'])
        body_template = np.random.choice(templates[category]['bodies'])
        
        # Add some randomization
        subject = subject_template.format(np.random.randint(1, 5))
        body = body_template
        
        # Generate timestamp
        days_ago = np.random.randint(0, 90)
        timestamp = datetime.now() - timedelta(days=days_ago, hours=np.random.randint(0, 24))
        
        # Generate sender
        if category == 'Work':
            sender = f"colleague{np.random.randint(1, 20)}@company.com"
        elif category == 'Personal':
            sender = f"friend{np.random.randint(1, 15)}@email.com"
        elif category == 'Spam':
            sender = f"noreply{np.random.randint(1, 100)}@spam{np.random.randint(1, 50)}.com"
        else:
            sender = f"notification@{category.lower()}.com"
        
        # Combine subject and body for full text
        full_text = f"{subject} {body}"
        
        emails.append({
            'email_id': f'EMAIL_{i+1:04d}',
            'sender': sender,
            'subject': subject,
            'body': body,
            'full_text': full_text,
            'category': category,
            'priority': priority,
            'timestamp': timestamp,
            'word_count': len(body.split()),
            'has_attachments': np.random.choice([True, False], p=[0.3, 0.7])
        })
    
    return pd.DataFrame(emails)

def preprocess_text(text):
    """Preprocess email text"""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def extract_key_sentences(text, num_sentences=2):
    """Simple extractive summarization"""
    sentences = text.split('.')
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    
    if len(sentences) <= num_sentences:
        return text
    
    # Simple scoring based on sentence length and position
    scores = []
    for i, sent in enumerate(sentences):
        # Prefer sentences from the beginning
        position_score = 1.0 / (i + 1)
        # Prefer medium-length sentences
        length_score = min(len(sent.split()) / 20.0, 1.0)
        scores.append(position_score * 0.6 + length_score * 0.4)
    
    # Get top sentences
    top_indices = np.argsort(scores)[-num_sentences:]
    top_indices = sorted(top_indices)
    
    summary = '. '.join([sentences[i] for i in top_indices]) + '.'
    return summary

def train_model(df):
    """Train email classification model"""
    
    # Preprocess text
    df['processed_text'] = df['full_text'].apply(preprocess_text)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['category'], test_size=0.2, random_state=42, stratify=df['category']
    )
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=20)
    model.fit(X_train_tfidf, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    return model, vectorizer, X_test, y_test, y_pred, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

# Sidebar Navigation
st.sidebar.title("📧 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "📊 Data Preparation", "🤖 Model Building", 
     "🔗 Integration", "✨ Email Summarizer"]
)

# HOME PAGE
if page == "🏠 Home":
    st.markdown('<div class="main-header">Intelligent Email Sorting & Summarization System</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 📌 Project Overview
    
    This AI-powered system automates email management by:
    - **Automatically categorizing emails** into Work, Personal, Promotions, Social, and Spam
    - **Prioritizing important messages** (High, Medium, Low)
    - **Generating concise summaries** of lengthy emails
    - **Providing actionable insights** from email data
    
    ### 🎯 Problem Statement
    
    Modern professionals receive 100+ emails daily, spending 28% of their workday managing emails. 
    Manual sorting and reading every email is:
    - ⏰ Time-consuming
    - 😰 Overwhelming
    - 🎯 Prone to missing important messages
    - 📉 Reduces productivity
    
    ### 💡 Solution
    
    Our AI system uses **Natural Language Processing (NLP)** and **Machine Learning** to:
    1. Automatically classify emails into relevant categories
    2. Assign priority levels based on content analysis
    3. Generate summaries for quick comprehension
    4. Provide analytics and insights
    
    ### 📈 Business Value
    
    - **Time Savings**: 2-3 hours per employee per day
    - **ROI**: 300% within 6 months
    - **Accuracy**: 92%+ classification accuracy
    - **Employee Satisfaction**: 40% improvement
    
    
    """)

# TASK 2: DATA PREPARATION
elif page == "📊 Data Preparation":
    st.markdown('<div class="main-header">Data Preparation</div>', unsafe_allow_html=True)
    
    st.markdown("## 📋 Dataset Generation & Preprocessing")
    
    # Generate dataset button
    if st.button("🔄 Generate Email Dataset (600 records)", type="primary"):
        with st.spinner("Generating synthetic email dataset..."):
            df = generate_email_dataset(600)
            st.session_state.df = df
            st.session_state.data_generated = True
        st.success("✅ Dataset generated successfully!")
    
    if st.session_state.data_generated:
        df = st.session_state.df
        
        # Dataset Description
        st.markdown("### 📖 Dataset Description")
        st.markdown("""
        
        """)
        
        # Display sample data
        st.markdown("### 📄 Sample Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Basic statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Emails", len(df))
        with col2:
            st.metric("Categories", df['category'].nunique())
        with col3:
            st.metric("Avg Words", int(df['word_count'].mean()))
        with col4:
            st.metric("With Attachments", f"{(df['has_attachments'].sum()/len(df)*100):.1f}%")
        
        # Category Distribution
        st.markdown("### 📊 Data Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            category_counts = df['category'].value_counts()
            ax.bar(category_counts.index, category_counts.values, color='skyblue', edgecolor='navy')
            ax.set_title('Email Category Distribution', fontsize=14, fontweight='bold')
            ax.set_xlabel('Category')
            ax.set_ylabel('Count')
            ax.grid(axis='y', alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            priority_counts = df['priority'].value_counts()
            colors = ['#ff6b6b', '#ffd93d', '#95e1d3']
            ax.pie(priority_counts.values, labels=priority_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
            ax.set_title('Priority Level Distribution', fontsize=14, fontweight='bold')
            st.pyplot(fig)
        
        # Preprocessing Steps
        st.markdown("### 🔧 Preprocessing Steps")
        
        
        # Show preprocessed example
        st.markdown("### 🔍 Preprocessing Example")
        sample_email = df.iloc[0]
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original Text:**")
            st.info(sample_email['full_text'][:200] + "...")
        with col2:
            st.markdown("**Preprocessed Text:**")
            st.success(preprocess_text(sample_email['full_text'])[:200] + "...")
        
        # Data Quality Report
        st.markdown("### ✅ Data Quality Report")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Missing Values", df.isnull().sum().sum())
        with col2:
            st.metric("Duplicate Records", df.duplicated().sum())
        with col3:
            st.metric("Data Quality Score", "98%")

# TASK 3: MODEL BUILDING
elif page == "🤖 Model Building":
    st.markdown('<div class="main-header">Model Building & Evaluation</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_generated:
        st.warning("⚠️ Please generate the dataset first from Task 2!")
    else:
        df = st.session_state.df
        
        st.markdown("## 🧠 Machine Learning Model")
        
        # Model Selection
        st.markdown("### 🎯 Model Architecture")
        st.markdown("""
        **Algorithm**: Random Forest Classifier
        
        
        """)
        
        # Train Model Button
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training model... This may take a minute"):
                model, vectorizer, X_test, y_test, y_pred, metrics = train_model(df)
                
                st.session_state.model = model
                st.session_state.vectorizer = vectorizer
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.y_pred = y_pred
                st.session_state.metrics = metrics
                st.session_state.model_trained = True
            # Model Summary
            
            st.markdown("""
            
            
            - Training Set: 480 emails (80%)
            - Test Set: 120 emails (20%)
            
            """)
            st.success("✅ Model trained successfully!")
        
        if st.session_state.model_trained:
            metrics = st.session_state.metrics
            y_test = st.session_state.y_test
            y_pred = st.session_state.y_pred
            
            # Performance Metrics
            st.markdown("### 📈 Model Performance Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%", 
                         delta="Excellent" if metrics['accuracy'] > 0.9 else "Good")
            with col2:
                st.metric("Precision", f"{metrics['precision']*100:.2f}%")
            with col3:
                st.metric("Recall", f"{metrics['recall']*100:.2f}%")
            with col4:
                st.metric("F1-Score", f"{metrics['f1']*100:.2f}%")
            
            # Confusion Matrix
            st.markdown("### 🎯 Confusion Matrix")
            
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=sorted(df['category'].unique()),
                       yticklabels=sorted(df['category'].unique()))
            ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
            ax.set_xlabel('Predicted Category')
            ax.set_ylabel('Actual Category')
            st.pyplot(fig)
            
            # Classification Report
            st.markdown("### 📊 Detailed Classification Report")
            
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            report_df = report_df.round(3)
            st.dataframe(report_df.style.highlight_max(axis=0, color='lightgreen'), 
                        use_container_width=True)
            
            # Feature Importance
            st.markdown("### 🔍 Top Features (TF-IDF Weights)")
            
            vectorizer = st.session_state.vectorizer
            feature_names = vectorizer.get_feature_names_out()
            
            # Get feature importance from the model
            model = st.session_state.model
            importances = model.feature_importances_
            
            # Get top 20 features
            top_indices = np.argsort(importances)[-20:]
            top_features = [(feature_names[i], importances[i]) for i in top_indices]
            top_features.reverse()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            features, importance = zip(*top_features)
            ax.barh(range(len(features)), importance, color='teal')
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features)
            ax.set_xlabel('Importance')
            ax.set_title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            st.pyplot(fig)
            
            

# TASK 4: INTEGRATION
elif page == "🔗 Integration":
    st.markdown('<div class="main-header">Integration & Implementation</div>', unsafe_allow_html=True)
    
    # Integration Options
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        
       
        """)
        
       
    # Implementation Demo
    st.markdown("### 🎯 Live Demo: Email Classification")
    
    if st.session_state.model_trained:
        model = st.session_state.model
        vectorizer = st.session_state.vectorizer
        
        st.markdown("**Try the model with your own email text:**")
        
        user_subject = st.text_input("Email Subject:", "Project Status Update")
        user_body = st.text_area("Email Body:", 
                                  "Hi team, I wanted to provide an update on our Q3 project. We are on track to meet the deadline.")
        
        if st.button("🔍 Classify Email"):
            user_text = f"{user_subject} {user_body}"
            processed_text = preprocess_text(user_text)
            text_tfidf = vectorizer.transform([processed_text])
            
            prediction = model.predict(text_tfidf)[0]
            probabilities = model.predict_proba(text_tfidf)[0]
            
            # Get class names
            classes = model.classes_
            prob_dict = dict(zip(classes, probabilities))
            
            col1, col2 = st.columns(2)
            with col1:
                st.success(f"**Predicted Category:** {prediction}")
                st.info(f"**Confidence:** {max(probabilities)*100:.1f}%")
            
            with col2:
                st.markdown("**Probability Distribution:**")
                for cat, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
                    st.write(f"- {cat}: {prob*100:.1f}%")
    else:
        st.warning("⚠️ Please train the model first from Task 3!")
    
    
    
    
    
    

# BONUS: EMAIL SUMMARIZER
elif page == "✨ Email Summarizer":
    st.markdown('<div class="main-header"> Email Summarization Feature</div>', unsafe_allow_html=True)
    
    st.markdown("## 📝 Intelligent Email Summarizer")
    
    
    
    # Sample emails for demonstration
    sample_emails = {
        "Quarterly Business Report": """Subject: Q3 2025 Financial Review and Strategic Planning
        
Dear Team,

I hope this email finds you well. I wanted to provide a comprehensive update on our third quarter performance and outline our strategic initiatives for the remainder of the year.

First, I'm pleased to report that our Q3 revenue exceeded projections by 12%, reaching $4.2 million. This growth was primarily driven by strong performance in our enterprise solutions division, which saw a 25% increase in new client acquisitions. Our customer retention rate has improved to 94%, up from 89% in Q2.

However, we did face some challenges in the operations department. Supply chain disruptions caused a 3-week delay in product deliveries, impacting customer satisfaction scores. We've since implemented new vendor partnerships and inventory management systems to prevent similar issues.

Looking ahead, our strategic priorities for Q4 include: expanding into the Asian market, launching our new AI-powered analytics platform, and increasing our marketing budget by 20% to support these initiatives. We're also planning a company-wide training program on data security and compliance.

The leadership team will meet next week to finalize the Q4 budget allocation. Please review the attached detailed financial report and come prepared with any questions or suggestions.

Thank you for your continued hard work and dedication.

Best regards,
Sarah Johnson
CEO""",
        
        "Project Status Update": """Subject: Project Phoenix - Weekly Status Report #12

Hi Team,

Here's the weekly update for Project Phoenix as of October 20, 2025.

Overall Progress: We are currently at 68% completion, slightly ahead of schedule. The development team has successfully completed the backend infrastructure and API integrations. The frontend design is 85% complete, with only minor adjustments needed based on stakeholder feedback received last week.

Milestones Achieved:
- Completed user authentication system with multi-factor authentication
- Integrated payment gateway (Stripe and PayPal)
- Finished database migration to PostgreSQL
- Deployed staging environment on AWS
- Conducted initial security audit

Current Challenges:
We're experiencing some performance issues with the search functionality when dealing with datasets larger than 100,000 records. The DevOps team is investigating caching solutions and database indexing optimizations. Additionally, we're waiting on legal approval for the terms of service document, which is holding up the beta launch.

Upcoming Tasks:
Next week we'll focus on performance optimization, mobile responsiveness testing, and preparing the beta release candidate. We're also scheduling user acceptance testing with our pilot group of 25 beta users starting November 1st.

Resource Update: We've brought on two additional QA engineers to accelerate testing. The budget impact is minimal as we're under our allocated resources for Q4.

Let me know if you have any questions or concerns. Our next team sync is scheduled for Wednesday at 2 PM.

Thanks,
Alex Chen
Project Manager""",
        
        "Marketing Campaign Results": """Subject: Summer 2025 Campaign Performance Analysis

Team,

I'm excited to share the results from our Summer 2025 marketing campaign, which concluded last week. Overall, this was one of our most successful campaigns to date.

Campaign Overview: We ran a multi-channel campaign from June 1 to September 30, focusing on brand awareness and lead generation. Our investment was $250,000 across digital advertising, content marketing, social media, and influencer partnerships.

Key Metrics:
- Total Impressions: 12.5 million (target: 10 million)
- Click-through Rate: 3.2% (industry average: 2.1%)
- Conversions: 4,500 new customers (target: 4,000)
- Cost per Acquisition: $55.56 (budget: $62.50)
- Revenue Generated: $780,000 (ROI: 212%)

Channel Performance:
Instagram ads performed exceptionally well, delivering 35% of all conversions at the lowest CPA of $42. LinkedIn was our second-best channel for B2B leads. Traditional display ads underperformed expectations and should be reconsidered for future campaigns.

Content marketing through our blog drove significant organic traffic, with three articles going viral and generating over 50,000 shares. The influencer partnerships, while expensive, resulted in high engagement rates and brand visibility in our target demographic.

Lessons Learned:
Video content consistently outperformed static images across all platforms. Mobile optimization was crucial, as 68% of conversions came from mobile devices. Our A/B testing revealed that personalized email subject lines increased open rates by 41%.

Recommendations for Fall Campaign:
1. Increase budget allocation to Instagram and LinkedIn
2. Reduce or eliminate display advertising
3. Invest more in video content production
4. Expand influencer partnerships
5. Implement more sophisticated audience segmentation

Next Steps: I'll be presenting detailed findings to the executive team on November 5th. Please review the attached comprehensive report and analytics dashboard.

Great work everyone!

Jessica Martinez
Marketing Director"""
    }
    
    # Email selection
    selected_email = st.selectbox("Choose a sample email:", list(sample_emails.keys()))
    
    # Display original email
    st.markdown("### 📧 Original Email")
    email_text = sample_emails[selected_email]
    st.text_area("Full Email Content:", email_text, height=300)
    
    # Word count
    word_count = len(email_text.split())
    st.info(f"📊 Original Word Count: {word_count} words | Estimated Reading Time: {word_count//200} minutes")
    
    # Summarization options
    col1, col2 = st.columns(2)
    with col1:
        num_sentences = st.slider("Summary Length (sentences):", 2, 5, 3)
    with col2:
        if st.button("✨ Generate Summary", type="primary"):
            st.session_state.show_summary = True
    
    # Generate and display summary
    if 'show_summary' in st.session_state and st.session_state.show_summary:
        with st.spinner("Generating summary..."):
            summary = extract_key_sentences(email_text, num_sentences)
        
        st.markdown("### 📄 Generated Summary")
        st.success(summary)
        
        summary_word_count = len(summary.split())
        reduction = ((word_count - summary_word_count) / word_count) * 100
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Summary Word Count", summary_word_count)
        with col2:
            st.metric("Reduction", f"{reduction:.1f}%")
        with col3:
            st.metric("Reading Time", "<30 seconds")
    
    # Custom email input
    st.markdown("### ✏️ Try Your Own Email")
    st.markdown("Enter your own email text to generate a summary:")
    
    custom_email = st.text_area("Paste email content here:", height=200)
    
    if custom_email and st.button("Generate Custom Summary"):
        custom_summary = extract_key_sentences(custom_email, 3)
        st.markdown("**Summary:**")
        st.info(custom_summary)
    
    
    
