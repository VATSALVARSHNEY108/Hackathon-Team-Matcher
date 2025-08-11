# Hackathon Team Matcher
This Streamlit application uses machine learning and Google Gemini AI to create balanced and diverse teams for hackathons. It helps organizers efficiently form teams based on participant skills, experience, and preferences, and provides AI-powered insights to enhance team collaboration and project success.

Features
Participant Registration: A user-friendly form for participants to register, providing details about their skills, experience, role preferences, and project interests.
Participant Management: View registered participants, including summary statistics and visualizations of experience levels and role preferences. Search and filter participants based on various criteria.
Team Generation (ML-powered): Uses KMeans clustering to create teams based on skill diversity, experience balance, role distribution, and interest alignment. Organizers can specify the desired team size and number of teams.
Team Viewing and Export: View generated teams with details of members, including AI-powered suggestions (if Gemini API key is provided). Export team data to a CSV file.
AI-powered Insights (Gemini Integration): Leverages the Google Gemini API (requires API key) to provide:
Team-Specific Insights: Analysis of team strengths, potential project ideas, and recommendations for improvement.
Participant Pool Analysis: Overall assessment of participant skills, experience, and potential challenges.
Hackathon Preparation Checklist: AI-generated checklist for organizers to ensure a successful event.
Responsive Design: Uses Streamlit's wide layout for optimal viewing on various screen sizes.
Getting Started
Install Dependencies:

pip install -r requirements.txt

### where requirements.txt contains:

streamlit
pandas
numpy
scikit-learn
plotly
google-generativeai
aiohttp

Obtain a Google Gemini API Key: You'll need a Google Gemini API key to utilize the AI features. Instructions for obtaining a key are available in the app's sidebar.

## Run the Application:

streamlit run app.py 

(Replace app.py with the actual filename of your Streamlit script).

Configure API Key (Optional): Enter your Gemini API key in the application's sidebar to enable AI features.

Usage
The application has a sidebar for navigation:

Register Participants: Register participants with their details.
View Participants: View and manage registered participants.
Generate Teams: Generate teams using the ML algorithm and AI insights.
View Teams: View and export the generated teams.
AI Insights: Access in-depth AI-powered analysis and suggestions.
Technology Stack
Streamlit: For the web application framework.
Pandas & NumPy: For data manipulation and analysis.
Scikit-learn: For machine learning algorithms (KMeans clustering).
Plotly: For interactive visualizations.
Google Generative AI (Gemini): For AI-powered insights and suggestions.
Aiohttp: For asynchronous HTTP requests (optional, might be unused in this version).
Disclaimer
The AI-generated insights are based on the information provided by participants and the capabilities of the Google Gemini API. The accuracy and completeness of the suggestions are not guaranteed. Use this application as a tool to support, not replace, human judgment in team formation and hackathon planning.