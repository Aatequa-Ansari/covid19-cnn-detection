import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page Config
st.set_page_config(
    page_title="COVID-19 Detection",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def load_model():

    import os
    import gdown

    if not os.path.exists("covid_weights.weights.h5"):

        file_id = "16MLf4qspj9upKDpTXmdP3Wj2VXidNCHF"

        url = f"https://drive.google.com/uc?id={file_id}"

        gdown.download(
            url,
            "covid_weights.weights.h5",
            quiet=False
        )

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(224,224,3)),

        tf.keras.layers.Conv2D(
            64,
            (3,3),
            activation="relu"
        ),

        tf.keras.layers.MaxPooling2D(
            (2,2)
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        tf.keras.layers.Dropout(
            0.2
        ),

        tf.keras.layers.Dense(
            3,
            activation="softmax"
        )

    ])

    model.load_weights(
        "covid_weights.weights.h5"
    )

    return model

model = load_model()

classes = [
    "Covid",
    "Normal",
    "Viral Pneumonia"
]

st.title("COVID-19 Detection from Chest X-rays using CNN")

st.write(
    "Upload a Chest X-ray image to predict the disease category."
)

uploaded_file = st.file_uploader(
    "Choose an X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded X-ray",
        use_container_width=True
    )

    img = image.resize((224, 224))

    img_array = np.array(img)

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction)

    st.subheader("Prediction")

    st.success(
        classes[predicted_class]
    )

    st.subheader("Confidence Score")

    st.write(
        f"{confidence*100:.2f}%"
    )

st.write(
    "Build by Aatequa Ansari powered by Streamlit and TensorFlow")
