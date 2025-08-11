import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import google.generativeai as genai
import asyncio
import aiohttp

# Set page config
st.set_page_config(
    page_title="Hackathon Team Matcher",
    page_icon="🚀",
    layout="wide"
)

# Initialize session state
if 'participants' not in st.session_state:
    st.session_state.participants = []
if 'teams' not in st.session_state:
    st.session_state.teams = []
if 'gemini_api_key' not in st.session_state:
    st.session_state.gemini_api_key = ""
if 'ai_suggestions' not in st.session_state:
    st.session_state.ai_suggestions = {}


def main():
    st.title("🚀 Hackathon Team Matcher")
    st.markdown("*Use ML and AI to create balanced and diverse teams for your hackathon*")

    # API Key Configuration
    setup_gemini_api()

    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Register Participants", "View Participants", "Generate Teams", "View Teams",
                                      "AI Insights"])

    if page == "Register Participants":
        register_participants()
    elif page == "View Participants":
        view_participants()
    elif page == "Generate Teams":
        generate_teams()
    elif page == "View Teams":
        view_teams()
    elif page == "AI Insights":
        ai_insights_page()


def setup_gemini_api():
    """Setup Gemini API configuration"""
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 AI Configuration")

    # API Key input
    api_key = st.sidebar.text_input(
        "Gemini API Key",
        value=st.session_state.gemini_api_key,
        type="password",
        help="Enter your Google Gemini API key to enable AI suggestions"
    )

    if api_key != st.session_state.gemini_api_key:
        st.session_state.gemini_api_key = api_key
        if api_key:
            try:
                genai.configure(api_key=api_key)
                st.sidebar.success("✅ API Key configured!")
            except Exception as e:
                st.sidebar.error(f"❌ API Key error: {str(e)}")

    if not api_key:
        st.sidebar.info("💡 Add your Gemini API key to enable AI-powered suggestions and insights!")
        st.sidebar.markdown("[Get API Key](https://makersuite.google.com/app/apikey)")

    return bool(api_key)


def register_participants():
    st.header("📝 Register Participants")

    with st.form("participant_form"):
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Name*", placeholder="Enter full name")
            email = st.text_input("Email*", placeholder="email@example.com")
            experience_level = st.selectbox("Experience Level*",
                                            ["Beginner", "Intermediate", "Advanced", "Expert"])

        with col2:
            role_preference = st.selectbox("Preferred Role*",
                                           ["Frontend Developer", "Backend Developer", "Full Stack Developer",
                                            "Data Scientist", "ML Engineer", "Designer", "Product Manager", "DevOps"])
            team_size_pref = st.selectbox("Preferred Team Size", [3, 4, 5, 6])
            leadership_interest = st.checkbox("Interested in team leadership")

        # Skills section
        st.subheader("Skills & Technologies")
        col3, col4 = st.columns(2)

        with col3:
            programming_langs = st.multiselect("Programming Languages",
                                               ["Python", "JavaScript", "Java", "C++", "C#", "Go", "Rust", "Swift",
                                                "Kotlin", "PHP", "Ruby"])
            frameworks = st.multiselect("Frameworks & Libraries",
                                        ["React", "Angular", "Vue.js", "Node.js", "Django", "Flask", "Spring",
                                         "TensorFlow", "PyTorch", "Scikit-learn"])

        with col4:
            databases = st.multiselect("Databases",
                                       ["MySQL", "PostgreSQL", "MongoDB", "Redis", "SQLite", "Firebase", "DynamoDB"])
            tools = st.multiselect("Tools & Platforms",
                                   ["Git", "Docker", "AWS", "Azure", "GCP", "Figma", "Adobe Creative Suite", "Jupyter"])

        # Project interests
        st.subheader("Project Interests")
        interests = st.multiselect("Areas of Interest",
                                   ["Web Development", "Mobile Apps", "AI/ML", "Blockchain", "IoT", "Gaming",
                                    "Fintech", "Healthcare", "Education", "Sustainability", "Social Impact"])

        bio = st.text_area("Bio/Additional Info",
                           placeholder="Tell us about yourself, your goals, or anything else relevant...")

        submitted = st.form_submit_button("Register Participant", type="primary")

        if submitted:
            if name and email and experience_level and role_preference:
                participant = {
                    'name': name,
                    'email': email,
                    'experience_level': experience_level,
                    'role_preference': role_preference,
                    'team_size_pref': team_size_pref,
                    'leadership_interest': leadership_interest,
                    'programming_langs': programming_langs,
                    'frameworks': frameworks,
                    'databases': databases,
                    'tools': tools,
                    'interests': interests,
                    'bio': bio,
                    'registered_at': datetime.now().isoformat()
                }

                # Check if participant already exists
                existing = [p for p in st.session_state.participants if p['email'] == email]
                if existing:
                    st.error("Participant with this email already registered!")
                else:
                    st.session_state.participants.append(participant)
                    st.success(f"✅ {name} registered successfully!")
                    st.balloons()
            else:
                st.error("Please fill in all required fields marked with *")


def view_participants():
    st.header("👥 Registered Participants")

    if not st.session_state.participants:
        st.info("No participants registered yet. Go to 'Register Participants' to add some!")
        return

    # Convert to DataFrame for display
    df = pd.DataFrame(st.session_state.participants)

    # Summary stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Participants", len(df))
    with col2:
        st.metric("Beginners", len(df[df['experience_level'] == 'Beginner']))
    with col3:
        st.metric("Advanced/Expert", len(df[df['experience_level'].isin(['Advanced', 'Expert'])]))
    with col4:
        st.metric("Leadership Interest", len(df[df['leadership_interest'] == True]))

    # Visualizations
    col1, col2 = st.columns(2)

    with col1:
        # Experience level distribution
        exp_counts = df['experience_level'].value_counts()
        fig_exp = px.pie(values=exp_counts.values, names=exp_counts.index,
                         title="Experience Level Distribution")
        st.plotly_chart(fig_exp, use_container_width=True)

    with col2:
        # Role preferences
        role_counts = df['role_preference'].value_counts()
        fig_role = px.bar(x=role_counts.values, y=role_counts.index,
                          orientation='h', title="Role Preferences")
        st.plotly_chart(fig_role, use_container_width=True)

    # Detailed participant list
    st.subheader("Participant Details")

    # Search and filter
    search_term = st.text_input("🔍 Search participants", placeholder="Search by name, skills, or interests...")

    if search_term:
        # Filter participants based on search term
        filtered_participants = []
        for p in st.session_state.participants:
            search_fields = [
                p['name'].lower(),
                p['role_preference'].lower(),
                ' '.join(p['programming_langs']).lower(),
                ' '.join(p['frameworks']).lower(),
                ' '.join(p['interests']).lower(),
                p['bio'].lower()
            ]
            if any(search_term.lower() in field for field in search_fields):
                filtered_participants.append(p)
        df_display = pd.DataFrame(filtered_participants)
    else:
        df_display = df

    if not df_display.empty:
        # Display participants in cards
        for i, participant in enumerate(df_display.to_dict('records')):
            with st.expander(f"{participant['name']} - {participant['role_preference']}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Email:** {participant['email']}")
                    st.write(f"**Experience:** {participant['experience_level']}")
                    st.write(f"**Leadership Interest:** {'Yes' if participant['leadership_interest'] else 'No'}")
                with col2:
                    st.write(
                        f"**Programming Languages:** {', '.join(participant['programming_langs']) if participant['programming_langs'] else 'None'}")
                    st.write(
                        f"**Frameworks:** {', '.join(participant['frameworks']) if participant['frameworks'] else 'None'}")
                    st.write(
                        f"**Interests:** {', '.join(participant['interests']) if participant['interests'] else 'None'}")

                if participant['bio']:
                    st.write(f"**Bio:** {participant['bio']}")


def generate_teams():
    st.header("🤖 Generate Teams with ML")

    if len(st.session_state.participants) < 6:
        st.warning("You need at least 6 participants to generate meaningful teams.")
        return

    # Team generation parameters
    col1, col2 = st.columns(2)
    with col1:
        team_size = st.selectbox("Target Team Size", [3, 4, 5, 6], index=1)
        num_teams = st.number_input("Number of Teams", min_value=1, max_value=len(st.session_state.participants) // 2,
                                    value=len(st.session_state.participants) // team_size)

    with col2:
        balance_priority = st.selectbox("Balancing Priority",
                                        ["Skill Diversity", "Experience Balance", "Role Diversity",
                                         "Interest Alignment"])
        include_leadership = st.checkbox("Ensure each team has a potential leader", value=True)

    if st.button("🚀 Generate Teams", type="primary"):
        with st.spinner("Analyzing participants and generating optimal teams..."):
            teams = create_teams_ml(st.session_state.participants, num_teams, team_size,
                                    balance_priority, include_leadership)
            st.session_state.teams = teams

            # Generate AI suggestions if API key is available
            if st.session_state.gemini_api_key:
                with st.spinner("Getting AI insights for your teams..."):
                    ai_suggestions = generate_team_suggestions(teams)
                    st.session_state.ai_suggestions = ai_suggestions

        st.success("✅ Teams generated successfully!")
        st.balloons()

        # Display generated teams
        display_generated_teams(teams)


def create_teams_ml(participants, num_teams, team_size, balance_priority, include_leadership):
    """Use ML clustering to create balanced teams"""
    df = pd.DataFrame(participants)

    # Create feature vectors for each participant
    features = []

    for _, participant in df.iterrows():
        feature_vector = []

        # Experience level (numerical)
        exp_mapping = {'Beginner': 1, 'Intermediate': 2, 'Advanced': 3, 'Expert': 4}
        feature_vector.append(exp_mapping[participant['experience_level']])

        # Role preference (one-hot encoded)
        roles = ["Frontend Developer", "Backend Developer", "Full Stack Developer",
                 "Data Scientist", "ML Engineer", "Designer", "Product Manager", "DevOps"]
        role_vector = [1 if participant['role_preference'] == role else 0 for role in roles]
        feature_vector.extend(role_vector)

        # Skills (binary features for common skills)
        all_skills = ["Python", "JavaScript", "Java", "React", "Node.js", "Django", "MySQL", "Git", "AWS"]
        skill_vector = []
        participant_skills = (participant['programming_langs'] + participant['frameworks'] +
                              participant['databases'] + participant['tools'])
        for skill in all_skills:
            skill_vector.append(1 if skill in participant_skills else 0)
        feature_vector.extend(skill_vector)

        # Leadership interest
        feature_vector.append(1 if participant['leadership_interest'] else 0)

        # Interest areas
        all_interests = ["Web Development", "Mobile Apps", "AI/ML", "Blockchain", "IoT", "Gaming"]
        interest_vector = [1 if interest in participant['interests'] else 0 for interest in all_interests]
        feature_vector.extend(interest_vector)

        features.append(feature_vector)

    # Convert to numpy array and normalize
    X = np.array(features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Use KMeans clustering to create initial team assignments
    kmeans = KMeans(n_clusters=num_teams, random_state=42, n_init=10)
    cluster_assignments = kmeans.fit_predict(X_scaled)

    # Create initial teams
    teams = []
    for i in range(num_teams):
        team_members = []
        team_indices = np.where(cluster_assignments == i)[0]

        for idx in team_indices:
            team_members.append(participants[idx])

        teams.append({
            'id': i + 1,
            'members': team_members,
            'created_at': datetime.now().isoformat()
        })

    # Post-process teams to ensure balance
    teams = balance_teams(teams, include_leadership, team_size)

    return teams


def balance_teams(teams, include_leadership, target_size):
    """Post-process teams to ensure better balance"""

    # Ensure leadership distribution if required
    if include_leadership:
        for team in teams:
            has_leader = any(member['leadership_interest'] for member in team['members'])
            if not has_leader and len(team['members']) > 0:
                # Find a suitable leader from other teams
                for other_team in teams:
                    leaders = [m for m in other_team['members'] if m['leadership_interest']]
                    if len(leaders) > 1:  # If other team has multiple leaders
                        # Move one leader to this team
                        leader_to_move = leaders[0]
                        other_team['members'].remove(leader_to_move)

                        # Move a non-leader from current team to other team
                        if team['members']:
                            non_leaders = [m for m in team['members'] if not m['leadership_interest']]
                            if non_leaders:
                                member_to_move = non_leaders[0]
                                team['members'].remove(member_to_move)
                                other_team['members'].append(member_to_move)

                        team['members'].append(leader_to_move)
                        break

    # Balance team sizes
    while True:
        team_sizes = [len(team['members']) for team in teams]
        if max(team_sizes) - min(team_sizes) <= 1:
            break

        # Find teams that are too large or too small
        largest_team_idx = team_sizes.index(max(team_sizes))
        smallest_team_idx = team_sizes.index(min(team_sizes))

        if team_sizes[largest_team_idx] > target_size and len(teams[largest_team_idx]['members']) > 0:
            # Move member from largest to smallest team
            member_to_move = teams[largest_team_idx]['members'].pop()
            teams[smallest_team_idx]['members'].append(member_to_move)

    return teams


def display_generated_teams(teams):
    """Display the generated teams with statistics"""

    st.subheader("🎉 Generated Teams")

    for team in teams:
        with st.expander(f"Team {team['id']} ({len(team['members'])} members)", expanded=True):

            # Team statistics
            col1, col2, col3 = st.columns(3)

            experience_levels = [m['experience_level'] for m in team['members']]
            roles = [m['role_preference'] for m in team['members']]
            leaders = sum(1 for m in team['members'] if m['leadership_interest'])

            with col1:
                st.metric("Experience Diversity", len(set(experience_levels)))
                st.write("**Levels:** " + ", ".join(set(experience_levels)))

            with col2:
                st.metric("Role Diversity", len(set(roles)))
                st.write("**Roles:** " + ", ".join(set(roles)))

            with col3:
                st.metric("Potential Leaders", leaders)

            # AI Suggestions for this team (if available)
            if st.session_state.gemini_api_key and st.session_state.ai_suggestions:
                team_id_str = str(team['id'])
                if team_id_str in st.session_state.ai_suggestions:
                    st.markdown("### 🤖 AI Insights for this Team")
                    suggestions = st.session_state.ai_suggestions[team_id_str]

                    # Display suggestions in tabs
                    tab1, tab2, tab3 = st.tabs(["💡 Strengths", "🎯 Project Ideas", "⚠️ Recommendations"])

                    with tab1:
                        st.markdown(suggestions.get('strengths', 'No strengths identified'))
                    with tab2:
                        st.markdown(suggestions.get('project_ideas', 'No project ideas available'))
                    with tab3:
                        st.markdown(suggestions.get('recommendations', 'No recommendations available'))

            # Team members
            st.write("**Team Members:**")
            for member in team['members']:
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.write(f"**{member['name']}**")
                    if member['leadership_interest']:
                        st.write("👑 Leader")

                with col2:
                    st.write(f"{member['role_preference']} • {member['experience_level']}")
                    skills = member['programming_langs'] + member['frameworks']
                    if skills:
                        st.write("🛠️ " + ", ".join(skills[:5]) + ("..." if len(skills) > 5 else ""))


def view_teams():
    st.header("👥 Generated Teams")

    if not st.session_state.teams:
        st.info("No teams generated yet. Go to 'Generate Teams' to create some!")
        return

    # Team summary
    total_members = sum(len(team['members']) for team in st.session_state.teams)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Teams", len(st.session_state.teams))
    with col2:
        st.metric("Total Members", total_members)
    with col3:
        avg_size = total_members / len(st.session_state.teams) if st.session_state.teams else 0
        st.metric("Average Team Size", f"{avg_size:.1f}")

    # Export functionality
    if st.button("📥 Export Teams to CSV"):
        export_data = []
        for team in st.session_state.teams:
            for member in team['members']:
                export_data.append({
                    'Team ID': team['id'],
                    'Name': member['name'],
                    'Email': member['email'],
                    'Role': member['role_preference'],
                    'Experience': member['experience_level'],
                    'Leadership Interest': member['leadership_interest']
                })

        export_df = pd.DataFrame(export_data)
        csv = export_df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="hackathon_teams.csv",
            mime="text/csv"
        )

    # Display teams
    display_generated_teams(st.session_state.teams)

    # Team analysis
    if len(st.session_state.teams) > 1:
        st.subheader("📊 Team Analysis")

        # Experience distribution across teams
        team_exp_data = []
        for team in st.session_state.teams:
            exp_counts = {}
            for member in team['members']:
                exp = member['experience_level']
                exp_counts[exp] = exp_counts.get(exp, 0) + 1
            team_exp_data.append({
                'Team': f"Team {team['id']}",
                'Beginner': exp_counts.get('Beginner', 0),
                'Intermediate': exp_counts.get('Intermediate', 0),
                'Advanced': exp_counts.get('Advanced', 0),
                'Expert': exp_counts.get('Expert', 0)
            })

        exp_df = pd.DataFrame(team_exp_data)
        fig = px.bar(exp_df, x='Team', y=['Beginner', 'Intermediate', 'Advanced', 'Expert'],
                     title="Experience Level Distribution Across Teams")
        st.plotly_chart(fig, use_container_width=True)


def generate_team_suggestions(teams):
    """Generate AI suggestions for each team using Gemini API"""
    if not st.session_state.gemini_api_key:
        return {}

    suggestions = {}

    try:
        model = genai.GenerativeModel('gemini-pro')

        for team in teams:
            # Prepare team data for AI analysis
            team_summary = create_team_summary(team)

            prompt = f"""
            Analyze this hackathon team and provide insights:

            {team_summary}

            Please provide:
            1. **Team Strengths**: What are the key strengths of this team composition?
            2. **Project Ideas**: Suggest 3 specific project ideas that would leverage their skills well
            3. **Recommendations**: What should they focus on or what gaps might they need to address?

            Format your response in markdown with clear sections.
            """

            response = model.generate_content(prompt)

            # Parse the response into sections
            response_text = response.text
            sections = parse_ai_response(response_text)

            suggestions[str(team['id'])] = sections

    except Exception as e:
        st.error(f"Error generating AI suggestions: {str(e)}")
        return {}

    return suggestions


def create_team_summary(team):
    """Create a summary of team composition for AI analysis"""
    summary = f"Team {team['id']} - {len(team['members'])} members:\n"

    for member in team['members']:
        skills = member['programming_langs'] + member['frameworks'] + member['databases']
        interests = member['interests']

        summary += f"""
        - {member['name']}: {member['role_preference']} ({member['experience_level']})
          Skills: {', '.join(skills[:8]) if skills else 'None specified'}
          Interests: {', '.join(interests[:5]) if interests else 'None specified'}
          Leadership: {'Yes' if member['leadership_interest'] else 'No'}
        """

    return summary


def parse_ai_response(response_text):
    """Parse AI response into structured sections"""
    sections = {
        'strengths': '',
        'project_ideas': '',
        'recommendations': ''
    }

    # Simple parsing based on common patterns
    lines = response_text.split('\n')
    current_section = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Detect section headers
        line_lower = line.lower()
        if 'strength' in line_lower and ('**' in line or '#' in line):
            current_section = 'strengths'
            continue
        elif 'project' in line_lower and 'idea' in line_lower and ('**' in line or '#' in line):
            current_section = 'project_ideas'
            continue
        elif 'recommend' in line_lower and ('**' in line or '#' in line):
            current_section = 'recommendations'
            continue

        # Add content to current section
        if current_section:
            if sections[current_section]:
                sections[current_section] += '\n'
            sections[current_section] += line

    # Fallback: if parsing failed, put everything in strengths
    if not any(sections.values()):
        sections['strengths'] = response_text

    return sections


def ai_insights_page():
    """Dedicated page for AI insights and suggestions"""
    st.header("🤖 AI Insights & Suggestions")

    if not st.session_state.gemini_api_key:
        st.warning("⚠️ Please configure your Gemini API key in the sidebar to access AI insights.")
        return

    if not st.session_state.participants:
        st.info("📝 No participants registered yet. Register some participants first!")
        return

    # Overall participant analysis
    st.subheader("📊 Participant Pool Analysis")

    if st.button("🔍 Analyze Participant Pool", type="primary"):
        with st.spinner("AI is analyzing your participant pool..."):
            pool_analysis = analyze_participant_pool(st.session_state.participants)
            if pool_analysis:
                st.markdown("### 🎯 AI Analysis Results")
                st.markdown(pool_analysis)

    # Team-specific insights
    if st.session_state.teams:
        st.subheader("👥 Team-Specific Insights")

        team_options = [f"Team {team['id']}" for team in st.session_state.teams]
        selected_team = st.selectbox("Select a team for detailed analysis", team_options)

        if selected_team:
            team_id = int(selected_team.split()[-1])
            selected_team_data = next((team for team in st.session_state.teams if team['id'] == team_id), None)

            if selected_team_data:
                col1, col2 = st.columns(2)

                with col1:
                    if st.button("💡 Get Project Recommendations"):
                        with st.spinner("Generating project recommendations..."):
                            project_recs = get_project_recommendations(selected_team_data)
                            if project_recs:
                                st.markdown("### 🚀 Project Recommendations")
                                st.markdown(project_recs)

                with col2:
                    if st.button("🔧 Get Collaboration Tips"):
                        with st.spinner("Generating collaboration tips..."):
                            collab_tips = get_collaboration_tips(selected_team_data)
                            if collab_tips:
                                st.markdown("### 🤝 Collaboration Tips")
                                st.markdown(collab_tips)

    # Hackathon preparation insights
    st.subheader("🎯 Hackathon Preparation")

    hackathon_theme = st.text_input("Hackathon Theme (optional)",
                                    placeholder="e.g., Sustainability, AI for Good, Fintech Innovation")

    if st.button("📋 Get Preparation Checklist") and st.session_state.participants:
        with st.spinner("Creating personalized preparation checklist..."):
            checklist = create_preparation_checklist(st.session_state.participants, hackathon_theme)
            if checklist:
                st.markdown("### ✅ Preparation Checklist")
                st.markdown(checklist)


def analyze_participant_pool(participants):
    """Analyze the overall participant pool using AI"""
    if not st.session_state.gemini_api_key:
        return None

    try:
        model = genai.GenerativeModel('gemini-pro')

        # Create participant summary
        summary = f"Hackathon Participant Pool Analysis - {len(participants)} participants:\n\n"

        # Aggregate data
        roles = {}
        experience_levels = {}
        skills = {}
        interests = {}

        for participant in participants:
            # Count roles
            role = participant['role_preference']
            roles[role] = roles.get(role, 0) + 1

            # Count experience levels
            exp = participant['experience_level']
            experience_levels[exp] = experience_levels.get(exp, 0) + 1

            # Count skills
            all_skills = participant['programming_langs'] + participant['frameworks'] + participant['databases']
            for skill in all_skills:
                skills[skill] = skills.get(skill, 0) + 1

            # Count interests
            for interest in participant['interests']:
                interests[interest] = interests.get(interest, 0) + 1

        summary += f"Role Distribution: {roles}\n"
        summary += f"Experience Levels: {experience_levels}\n"
        summary += f"Top Skills: {dict(list(sorted(skills.items(), key=lambda x: x[1], reverse=True))[:10])}\n"
        summary += f"Popular Interests: {dict(list(sorted(interests.items(), key=lambda x: x[1], reverse=True))[:8])}\n"

        prompt = f"""
        Analyze this hackathon participant pool and provide insights:

        {summary}

        Please provide:
        1. **Strengths**: What are the key strengths of this participant pool?
        2. **Potential Challenges**: What gaps or imbalances might affect team formation?
        3. **Recommendations**: How can the organizers best leverage this talent pool?
        4. **Optimal Team Strategy**: What team formation strategy would work best for this group?

        Keep it concise and actionable.
        """

        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        st.error(f"Error analyzing participant pool: {str(e)}")
        return None


def get_project_recommendations(team):
    """Get AI-generated project recommendations for a specific team"""
    if not st.session_state.gemini_api_key:
        return None

    try:
        model = genai.GenerativeModel('gemini-pro')

        team_summary = create_team_summary(team)

        prompt = f"""
        Based on this hackathon team composition, suggest specific project ideas:

        {team_summary}

        Please suggest 5 specific, achievable project ideas that:
        1. Leverage their collective skills effectively
        2. Are feasible for a hackathon timeframe (24-48 hours)
        3. Have clear value propositions
        4. Match their interests and experience levels

        For each project, provide:
        - Project name and brief description
        - Why it's a good fit for this team
        - Key features to focus on
        - Tech stack recommendations
        """

        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        st.error(f"Error generating project recommendations: {str(e)}")
        return None


def get_collaboration_tips(team):
    """Get AI-generated collaboration tips for a specific team"""
    if not st.session_state.gemini_api_key:
        return None

    try:
        model = genai.GenerativeModel('gemini-pro')

        team_summary = create_team_summary(team)

        prompt = f"""
        Provide collaboration and teamwork advice for this hackathon team:

        {team_summary}

        Please provide specific advice on:
        1. **Role Assignment**: How should they divide responsibilities?
        2. **Communication**: Best practices for this team composition
        3. **Workflow**: Recommended development workflow and tools
        4. **Potential Conflicts**: What to watch out for and how to manage differences
        5. **Success Strategies**: How to maximize their chances of success

        Make it practical and actionable for a hackathon setting.
        """

        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        st.error(f"Error generating collaboration tips: {str(e)}")
        return None


def create_preparation_checklist(participants, theme=""):
    """Create a preparation checklist based on participant pool and theme"""
    if not st.session_state.gemini_api_key:
        return None

    try:
        model = genai.GenerativeModel('gemini-pro')

        # Aggregate participant data
        all_skills = []
        all_interests = []
        experience_summary = {}

        for participant in participants:
            all_skills.extend(participant['programming_langs'] + participant['frameworks'])
            all_interests.extend(participant['interests'])
            exp = participant['experience_level']
            experience_summary[exp] = experience_summary.get(exp, 0) + 1

        skills_summary = list(set(all_skills))
        interests_summary = list(set(all_interests))

        prompt = f"""
        Create a hackathon preparation checklist for organizers based on this participant data:

        Participant Count: {len(participants)}
        Experience Distribution: {experience_summary}
        Available Skills: {skills_summary[:15]}
        Participant Interests: {interests_summary}
        Hackathon Theme: {theme if theme else "General/Open Theme"}

        Provide a comprehensive checklist covering:
        1. **Pre-Event Setup**: What should organizers prepare?
        2. **Resource Recommendations**: Tools, APIs, datasets that would be valuable
        3. **Mentorship Areas**: What expertise should mentors have?
        4. **Judging Criteria**: What should judges look for given the participant skills?
        5. **Common Challenges**: What issues might arise and how to prevent them?

        Make it actionable for hackathon organizers.
        """

        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        st.error(f"Error creating preparation checklist: {str(e)}")
        return None


if __name__ == "__main__":
    main()