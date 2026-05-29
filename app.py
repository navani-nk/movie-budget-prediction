import streamlit as st
import joblib
import numpy as np


# Load trained model
model = joblib.load(
    'random_forest_model.pkl'
)


# Title
st.title("Movie Budget Category Prediction")


# User inputs

duration = st.number_input("Duration")

director_facebook_likes = st.number_input(
    "Director Facebook Likes"
)

actor_1_facebook_likes = st.number_input(
    "Actor 1 Facebook Likes"
)

actor_2_facebook_likes = st.number_input(
    "Actor 2 Facebook Likes"
)

actor_3_facebook_likes = st.number_input(
    "Actor 3 Facebook Likes"
)

movie_facebook_likes = st.number_input(
    "Movie Facebook Likes"
)

num_voted_users = st.number_input(
    "Number of Voted Users"
)

gross = st.number_input("Gross")

imdb_score = st.number_input("IMDb Score")

title_year = st.number_input("Title Year")

genres = st.number_input("Genres Encoded Value")

language = st.number_input("Language Encoded Value")

country = st.number_input("Country Encoded Value")

num_critic_for_reviews = st.number_input(
    "Critic Reviews"
)

num_user_for_reviews = st.number_input(
    "User Reviews"
)

cast_total_facebook_likes = st.number_input(
    "Cast Total Facebook Likes"
)

facenumber_in_poster = st.number_input(
    "Face Number In Poster"
)

aspect_ratio = st.number_input(
    "Aspect Ratio"
)

content_rating = st.number_input(
    "Content Rating Encoded Value"
)


# Prediction button

if st.button("Predict"):

    features = np.array([[
        duration,
        director_facebook_likes,
        actor_1_facebook_likes,
        actor_2_facebook_likes,
        actor_3_facebook_likes,
        movie_facebook_likes,
        num_voted_users,
        gross,
        imdb_score,
        title_year,
        genres,
        language,
        country,
        num_critic_for_reviews,
        num_user_for_reviews,
        cast_total_facebook_likes,
        facenumber_in_poster,
        aspect_ratio,
        content_rating
    ]])

    prediction = model.predict(features)

    st.success(
        f"Predicted Budget Category : {prediction[0]}"
    )
