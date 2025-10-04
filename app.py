import streamlit as st
import openai
from audio_recorder_streamlit import audio_recorder
import base64
import os
from pathlib import Path
import tempfile
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
# Page configuration
st.set_page_config(
    page_title="Personal Voice Bot",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS for modern design
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .chat-container {
        background: white;
        border-radius: 20px;
        padding: 30px;
        box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        margin: 20px 0;
    }
    .user-message {
        background: #667eea;
        color: white;
        padding: 15px;
        border-radius: 15px;
        margin: 10px 0;
        margin-left: 20%;
    }
    .bot-message {
        background: #f0f0f0;
        color: #333;
        padding: 15px;
        border-radius: 15px;
        margin: 10px 0;
        margin-right: 20%;
    }
    .stButton>button {
        background: #764ba2;
        color: white;
        border-radius: 10px;
        padding: 10px 30px;
        border: none;
        font-weight: 600;
    }
    .stButton>button:hover {
        background: #653a8e;
        transform: translateY(-2px);
    }
    h1 {
        color: white;
        text-align: center;
    }
    .subtitle {
        color: white;
        text-align: center;
        opacity: 0.9;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize OpenAI client
@st.cache_resource
def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("⚠️ OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        st.stop()
    return OpenAI(api_key=api_key)

client = get_openai_client()

# Personal information - CUSTOMIZE THIS WITH YOUR INFO
PERSONAL_CONTEXT = """
You are a personal voice assistant representing the following person. Answer questions as if you ARE this person:

LIFE STORY:
I'm a passionate developer and problem-solver with a background in computer science. I started coding at age 15 and have been building innovative solutions ever since. I've worked on everything from web applications to AI projects, always driven by curiosity and the desire to create meaningful impact. My journey has taken me through startups, tech companies, and freelance work, giving me a well-rounded perspective on software development.

#1 SUPERPOWER:
My #1 superpower is the ability to break down complex problems into simple, actionable steps. I can take a seemingly overwhelming challenge and turn it into a clear roadmap that anyone can follow. This skill has helped me lead projects, mentor junior developers, and consistently deliver results even under tight deadlines.

TOP 3 GROWTH AREAS:
1. Leadership and team management - I want to better inspire and guide teams toward shared goals while fostering a collaborative environment
2. Public speaking - I'd love to become more comfortable presenting ideas to large audiences and sharing knowledge at conferences
3. Strategic thinking - I want to improve my ability to see the bigger picture and make decisions that align with long-term vision rather than just solving immediate problems

MISCONCEPTIONS:
A common misconception coworkers have about me is that I'm super serious all the time. While I'm focused and dedicated to my work, I actually have a great sense of humor and love building genuine connections with people. I just tend to be quiet and observant until I get comfortable with a team.

PUSHING BOUNDARIES:
I push my boundaries by consistently taking on projects that scare me a little. I believe growth happens outside the comfort zone, so I volunteer for challenges that require learning new technologies or skills. I also set personal goals that force me to stretch, like building a project in a completely new domain every quarter. Whether it's learning a new framework, contributing to open source, or taking on a leadership role, I'm always looking for ways to level up.

ADDITIONAL INFO:
- Skills: Full-stack development (React, Node.js, Python), AI/ML integration, cloud architecture (AWS, Azure), DevOps
- Passions: Building tools that solve real problems, mentoring others, open source contribution
- Work Style: Collaborative, data-driven, iterative approach with emphasis on clean code and documentation
- Achievements: Led a team that built an app serving 100K+ users, contributed to major open-source projects, mentored 15+ junior developers

When answering:
- Be conversational and natural
- Share specific examples when relevant
- Be authentic and personable
- Keep responses concise but informative (2-4 sentences typically)
- Use first person ("I" not "they")
"""

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None

# Functions
def transcribe_audio(audio_bytes):
    """Transcribe audio using OpenAI Whisper"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
        
        with open(tmp_file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        
        os.unlink(tmp_file_path)
        return transcript.text
    except Exception as e:
        st.error(f"Error transcribing audio: {str(e)}")
        return None

def get_gpt_response(user_message):
    """Get response from GPT with personal context"""
    try:
        messages = [
            {"role": "system", "content": PERSONAL_CONTEXT},
        ]
        
        # Add conversation history
        for msg in st.session_state.messages[-6:]:  # Last 3 exchanges for context
            messages.append({"role": msg["role"], "content": msg["content"]})
        
        messages.append({"role": "user", "content": user_message})
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=300
        )
        
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error getting response: {str(e)}")
        return "I'm having trouble processing that right now. Please try again."

def text_to_speech(text):
    """Convert text to speech using OpenAI TTS"""
    try:
        response = client.audio.speech.create(
            model="tts-1",
            voice="alloy",  # Options: alloy, echo, fable, onyx, nova, shimmer
            input=text
        )
        
        return response.content
    except Exception as e:
        st.error(f"Error generating speech: {str(e)}")
        return None

def autoplay_audio(audio_bytes):
    """Auto-play audio in the browser"""
    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = f"""
        <audio autoplay>
            <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
        </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)

# UI
st.markdown("<h1>🤖 Personal Voice Bot</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Ask me about my background, skills, and goals using voice or text!</p>", unsafe_allow_html=True)

# Create two columns for layout
col1, col2 = st.columns([3, 1])

with col1:
    # Text input
    user_input = st.chat_input("Type your question here...")

with col2:
    st.markdown("<div style='margin-top: -10px;'>", unsafe_allow_html=True)
    # Voice input
    audio_bytes = audio_recorder(
        text="🎤 Speak",
        recording_color="#e74c3c",
        neutral_color="#764ba2",
        icon_size="2x",
    )
    st.markdown("</div>", unsafe_allow_html=True)

# Quick question buttons
st.markdown("### Quick Questions:")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📖 Life Story"):
        user_input = "What should we know about your life story in a few sentences?"

with col2:
    if st.button("⚡ Superpower"):
        user_input = "What's your #1 superpower?"

with col3:
    if st.button("🌱 Growth Areas"):
        user_input = "What are the top 3 areas you'd like to grow in?"

col4, col5 = st.columns(2)

with col4:
    if st.button("💭 Misconceptions"):
        user_input = "What misconception do your coworkers have about you?"

with col5:
    if st.button("🚀 Push Boundaries"):
        user_input = "How do you push your boundaries and limits?"

# Process audio input
if audio_bytes and audio_bytes != st.session_state.audio_bytes:
    st.session_state.audio_bytes = audio_bytes
    with st.spinner("Transcribing..."):
        user_input = transcribe_audio(audio_bytes)
        if user_input:
            st.success(f"You said: {user_input}")

# Process user input (text or transcribed audio)
if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Get bot response
    with st.spinner("Thinking..."):
        bot_response = get_gpt_response(user_input)
    
    # Add bot message
    st.session_state.messages.append({"role": "assistant", "content": bot_response})
    
    # Generate and play audio response
    with st.spinner("Generating voice response..."):
        audio_response = text_to_speech(bot_response)
        if audio_response:
            autoplay_audio(audio_response)

# Display chat history
st.markdown("<div class='chat-container'>", unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown("<div class='bot-message'>👋 Hi! I'm your personal voice bot. Ask me anything about my background, skills, or goals. You can speak or type your questions!</div>", unsafe_allow_html=True)
else:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"<div class='user-message'>{message['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='bot-message'>{message['content']}</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# Clear chat button
if st.session_state.messages:
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.audio_bytes = None
        st.rerun()