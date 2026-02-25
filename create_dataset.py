import pandas as pd

# ======================
# Create dataset with UNKNOWN intent
# ======================

# Your existing intents (20 examples each as in your original)
grammar_check = [
    "Can you correct my sentence?", "Please check my grammar",
    "My sentence is wrong, can you help?", "Could you fix my grammar mistakes?",
    "Check my English sentence for errors", "Am I using the right tense here?",
    "Please review this sentence", "Help me correct my English",
    "Is this sentence correct?", "Correct my sentence if it is wrong",
    "I need someone to check my grammar", "Check my sentence structure",
    "Correct any mistakes in my writing", "My English sentence may have mistakes",
    "Please help me fix grammar errors", "Can you help me with verb tenses?",
    "Correct my paragraph for grammar mistakes", "Check my writing for errors",
    "Are there any grammar mistakes here?", "Review my sentence for correctness"
]

writing_task = [
    "Give me a writing task 2", "Provide a writing prompt for practice",
    "I want a writing essay to complete", "Give me an IELTS essay topic",
    "Suggest a writing topic", "Provide a practice essay question",
    "Give me a sample task 2 question", "I need a new essay to write",
    "Provide a topic for Task 2 practice", "Give me an IELTS Writing task",
    "Can you provide a debate topic for writing?", "Give me a controversial topic to write about",
    "Suggest an opinion essay topic", "Provide a cause-effect essay prompt",
    "Give me a discussion essay topic", "Provide a solution essay topic",
    "Suggest a pros-cons essay topic", "Give me an advantage-disadvantage topic",
    "Provide a problem-solution essay question", "Give me a task 2 practice essay"
]

speaking_practice = [
    "I like travel because it makes me happy", "I enjoy reading books in my free time",
    "Describe your favorite holiday", "I like learning new languages",
    "My favorite hobby is painting", "I enjoy spending time with friends",
    "I love watching movies", "I like playing football",
    "I enjoy listening to music", "Talk about your last vacation",
    "Explain why you enjoy your favorite hobby", "Describe your daily routine",
    "Tell me about your favorite food", "Explain your study routine",
    "Talk about your favorite book", "Describe your hometown",
    "Talk about a memorable trip", "Explain your favorite sport",
    "Describe a recent event you attended", "Talk about your favorite subject"
]

speaking_topic = [
    "Give me a speaking task", "I want to practice speaking English",
    "How do I improve my speaking skills?", "Can you help me practice speaking?",
    "Give me a topic to speak about", "I need a speaking practice question",
    "Provide a speaking cue card", "Give me an IELTS speaking part 1 question",
    "Give me an IELTS speaking part 2 topic", "Give me an IELTS speaking part 3 question",
    "Suggest a speaking topic for practice", "I want to practice speaking, give me a topic",
    "What should I talk about?", "Provide a discussion topic",
    "Give me a conversation starter", "I need a topic for my speaking practice",
    "Can you give me a speaking prompt?", "Give me a random speaking topic",
    "I want to practice for IELTS speaking", "Give me a cue card for speaking"
]

general_greeting = [
    "Hello", "Hi", "Hey", "Good morning", "Good afternoon",
    "Good evening", "Hi there", "Hello, how are you?", "Hey, what's up?",
    "Greetings", "Hi, nice to meet you", "Hello there", "Hey, how's it going?",
    "Good day", "Hi, how can you help me?", "Hello, I need assistance",
    "Hey, are you there?", "Hi, I'm new here", "Hello, can you help me?",
    "Hi, I have a question"
]

thanks = [
    "Thank you", "Thanks", "Thank you so much", "Thanks a lot",
    "Thanks for your help", "I appreciate your help", "Thank you very much",
    "Thanks, that was helpful", "Many thanks", "Thanks a bunch",
    "Thank you, that's great", "Thanks, I appreciate it", "Thank you for the information",
    "Thanks for explaining", "Thank you, that's clear now", "Thanks a million",
    "Thank you kindly", "Thanks, you're awesome", "Thank you for your time",
    "I'm grateful for your help"
]

goodbye = [
    "Goodbye", "Bye", "See you later", "See you soon", "Take care",
    "Farewell", "Bye bye", "See you", "Have a nice day", "Talk to you later",
    "Catch you later", "Bye for now", "Have a great day", "See you next time",
    "I'm leaving now", "Got to go, bye", "Take it easy", "Peace out",
    "Until next time", "Bye, thanks for your help"
]

# UNKNOWN intent examples (30 examples)
unknown = [
    "What's the weather like today?", "Tell me a joke", "Who is the president?",
    "What time is it?", "How old are you?", "Do you like pizza?",
    "What's your favorite color?", "Can you sing a song?", "Tell me a story",
    "What is the meaning of life?", "What's your name?", "Where are you from?",
    "Are you human?", "Do you have feelings?", "What's the capital of France?",
    "How tall is Mount Everest?", "Who invented the telephone?", "How to lose weight?",
    "How to make money fast?", "What's 2+2?", "How to cook pasta?",
    "What's your favorite movie?", "Recommend a good book", "Do you believe in ghosts?",
    "How to learn Python?", "What's up?", "How's it going?", "Did you watch the game?",
    "Why is the sky blue?", "How do airplanes fly?"
]

# Combine all texts
all_texts = grammar_check + writing_task + speaking_practice + speaking_topic + general_greeting + thanks + goodbye + unknown

# Combine all intents
all_intents = (["grammar_check"] * len(grammar_check) + 
               ["writing_task"] * len(writing_task) + 
               ["speaking_practice"] * len(speaking_practice) + 
               ["speaking_topic"] * len(speaking_topic) + 
               ["general_greeting"] * len(general_greeting) + 
               ["thanks"] * len(thanks) + 
               ["goodbye"] * len(goodbye) +
               ["unknown"] * len(unknown))

# Create DataFrame
df = pd.DataFrame({"text": all_texts, "intent": all_intents})

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
df.to_csv("ielts_bot_dataset_expanded.csv", index=False)
print(f"✅ Dataset created with {len(df)} samples")
print(df['intent'].value_counts())