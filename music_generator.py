import os
import glob
import numpy as np
import pretty_midi
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# 1. Read MIDI music files

MIDI_FOLDER = "/content/midi_data"

files = glob.glob(
    MIDI_FOLDER + "/**/*.mid",
    recursive=True
)

files += glob.glob(
    MIDI_FOLDER + "/**/*.midi",
    recursive=True
)

all_notes = []

for file in files:
    try:
        music = pretty_midi.PrettyMIDI(file)

        notes = []

        for instrument in music.instruments:
            notes.extend(instrument.notes)

        notes.sort(key=lambda n: n.start)

        all_notes.extend([n.pitch for n in notes])

    except Exception as error:
        print("Skipping:", file, error)

print("MIDI files:", len(files))
print("Notes extracted:", len(all_notes))

# 2. Prepare training data

sequence_length = 32

if len(all_notes) <= sequence_length:
    raise ValueError("Upload more MIDI files with enough notes.")

X = []
y = []

for i in range(len(all_notes) - sequence_length):
    X.append(all_notes[i:i + sequence_length])
    y.append(all_notes[i + sequence_length])

X = np.array(X, dtype=np.int32)
y = np.array(y, dtype=np.int32)

# 3. Build LSTM model

model = Sequential([
    Embedding(128, 64, input_length=sequence_length),
    LSTM(128, return_sequences=True),
    Dropout(0.2),
    LSTM(128),
    Dense(128, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 4. Train model

model.fit(
    X,
    y,
    epochs=30,
    batch_size=64,
    validation_split=0.1
)

# 5. Save trained model

model.save("/content/music_model.keras")

# 6. Generate new music

seed = list(X[0])
generated_notes = []

for _ in range(100):

    prediction = model.predict(
        np.array([seed]), verbose=0
    )

    probabilities = prediction[0]

    next_note = np.random.choice(
        np.arange(128),
        p=probabilities / probabilities.sum()
    )

    generated_notes.append(int(next_note))

    seed = seed[1:] + [int(next_note)]

# 7. Convert generated notes into MIDI

midi = pretty_midi.PrettyMIDI()

instrument = pretty_midi.Instrument(program=0)

for i, pitch in enumerate(generated_notes):

    note = pretty_midi.Note(
        velocity=90,
        pitch=pitch,
        start=i * 0.5,
        end=(i + 1) * 0.5
    )

    instrument.notes.append(note)

midi.instruments.append(instrument)

midi.write("/content/generated_music.mid")

print("AI music generated successfully!")
