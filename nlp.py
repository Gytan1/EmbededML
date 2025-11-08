from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences



sentencs=['the color is red','the color is blue']

tokenizer=Tokenizer(num_words=42,oov_token='<OOV>')
print("tokenizer:",tokenizer)

tokenizer.fit_on_texts(sentencs)
word_index=tokenizer.word_index
print('word_index',word_index)


sentencs=['the color is red','the color is blue','the color is green ','i like the colors red, green and blue']

sequences=tokenizer.texts_to_sequences(sentencs)
print('sequences:',sequences)


sequences=pad_sequences(sequences)
print('sequences(padded):',sequences)


