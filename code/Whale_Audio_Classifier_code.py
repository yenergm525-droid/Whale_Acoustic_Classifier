from scipy.signal import welch, butter, sosfilt
import numpy as np
import librosa
import math
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from Whale_audios import blue_array,hump_array,sperm_array

def peak_freq(some_species,blue = False):
    y_normalized,sr = audio(some_species,blue)
    magnitude = np.abs(fft(y_normalized,n=4096)) # fft(audio) is an array which we only care about its magnitude not - #'s
    frequencies = fftfreq(4096, 1/sr)
    positive = frequencies>=0
    magnitude = magnitude[positive]
    frequencies = frequencies[positive]
    if blue:                    #Incase we want to extract features from the blue whale in its natural frequencies (Uncompressed)
        frequencies = frequencies/10
    average_frequencies = np.average(frequencies)
    peak_freq = frequencies[np.argmax(magnitude)]
    distance = average_frequencies-peak_freq
    return distance
def mag(some_species):
    y_normalized,sr = audio(some_species);
    magnitude = np.abs(fft(y_normalized))
    frequencies = fftfreq(len(y_normalized),1/sr)
    positive = frequencies>=0
    magnitude = magnitude[positive]
    frequencies = frequencies[positive]
    return magnitude

def bandpass_filter(audio, sr, f_low, f_high, order=5):
    nyquist = sr / 2
    f_low   = max(f_low,  10.0)
    f_high  = min(f_high, nyquist - 1.0)
    sos = butter(order, [f_low / nyquist, f_high / nyquist], btype="band", output="sos")
    return sosfilt(sos, audio)

# Load
def audio(species_i,blue = False):
    audio_file = species_i
    y, sr = librosa.load(audio_file, duration=15, sr=65000)
    if blue:
        y = librosa.effects.time_stretch(y, rate = 0.1)
    # Process
    audio_filtered = bandpass_filter(y, sr=sr, f_low=80, f_high=30000)
    y_normalized = librosa.util.normalize(audio_filtered)
    return y_normalized,sr

def features(species_i, blue = False):
    y_normalized, sr = audio(species_i, blue)
    # Calculate PSD
    freqs, psd = welch(y_normalized, fs=sr, nperseg=4096)
    if blue:
        freqs = freqs / 10
    psd_norm = psd / (np.sum(psd) + 1e-10)
    return psd_norm,freqs

def k_nn_similarity(input_file, database_species,blue = False):
    sum_kl = 0
    p,freqsIn = features(input_file, blue)
    for i in range(4):
        q,freqsDB = features(database_species[i],blue)
        
        KL_divergence = np.sum(p * np.log((p+1e-10) / (q+1e-10)))
        similarity = np.exp(-KL_divergence/1)
        sum_kl += similarity
    return sum_kl /4

def mfcc_features(species,blue = False):
    audio_norm,sr = audio(species,blue)
    mfcc =librosa.feature.mfcc(y=audio_norm,sr=sr,n_mfcc=20)
    return np.mean(mfcc,axis=1)

def mfcc_comparison(input_file,species,blue = False):
    mfcc_input = mfcc_features(input_file, blue)
    result = 0
    for i in range(4):
        mfcc_db = mfcc_features(species[i],blue)
        diff = np.linalg.norm(mfcc_input - mfcc_db) 
        result += diff
    return result/4
def mag_compar(input_species,species):
    input_mag = mag(input_species)
    input_mag = input_mag/np.sum(input_mag)
    mag_result = 0
    for i in range(4):
        db_mag = mag(species[i])
        db_mag = db_mag/(np.sum(db_mag))
        min_len = min(len(input_mag),len(db_mag)) # accounting for some samples of less than 15s
        KL_div = np.sum((input_mag[:min_len]+1e-10) * np.log((input_mag[:min_len]+1e-10) / (db_mag[:min_len]+1e-10)))
        simil = np.exp(-KL_div)
        mag_result += simil
    return mag_result/4
#---------------------------Test Inputs Audio Files----------------------------------
#finn whale r"C:\Users\abdie\Downloads\atlfin_128_64_0-50-FinWhaleAtlantic-10x.wav"-blue whale type
#baluga whale r"C:\Users\abdie\Downloads\Dele-multisound-NOAA-Castellote-01-beluga-clip.mp3"-sperm
#Cuvier’s Beaked Whale "r"C:\Users\abdie\Downloads\Zica-clicks-NOAA-PAGroup-01-0.3x-HPF12kHz-cuviers-clip.mp3"- sperm
# blue_whale r"C:\Users\abdie\Downloads\atlblue_512_64_0-50_10x.wav"
#-------------------------------------------------------------------------------------
#------**************************************************************************-----
#------************************* MAIN *******************************************----
#------**************************************************************************-----
#-------------------------------------------------------------------------------------
input_file = r"C:\Users\abdie\Downloads\atlblue_512_64_0-50_10x.wav" # Input Audio
#-------------PSD SCORE-------------
PSD_HumpbackDB=round(k_nn_similarity(input_file,hump_array),3)  #SCORE BETWEEN INPUT AUDIO PSD and the BLUE WHALE PSD
PSD_SpermDB = round(k_nn_similarity(input_file,sperm_array),3)   #SCORE BETWEEN INPUT AUDIO PSD and the Sperm WHALE PSD
PSD_BlueDB =round(k_nn_similarity(input_file,blue_array,False),3) #SCORE BETWEEN INPUT AUDIO PSD and the Humpback WHALE PSD
#-------------Magnitude Score------
Mag_BlueWhaleDB = round(mag_compar(input_file,blue_array),3) 
Mag_SpermWhaleDB = round(mag_compar(input_file,sperm_array),3)
Mag_HumpbackDB = round(mag_compar(input_file,hump_array),3)

sum_mag = Mag_BlueWhaleDB + Mag_SpermWhaleDB + Mag_HumpbackDB

Mag_BlueWhaleDB = Mag_BlueWhaleDB/sum_mag
Mag_SpermWhaleDB = Mag_SpermWhaleDB/sum_mag
Mag_HumpbackDB = Mag_HumpbackDB/sum_mag
#----------MFCC SCORE----------------------
mfcc_hump = mfcc_comparison(input_file,hump_array)
mfcc_sperm = mfcc_comparison(input_file,sperm_array)
mfcc_blue = mfcc_comparison(input_file,blue_array,False)

mfcc_sum = mfcc_hump + mfcc_sperm + mfcc_blue
mfcc_hump = 1 - mfcc_hump/mfcc_sum
mfcc_sperm = 1 - mfcc_sperm/mfcc_sum
mfcc_blue = 1 -mfcc_blue/mfcc_sum
#---------------------weights + score calculation-----------
s_weights = 0.60
mfcc_weights= 1-0.60-0.2
mag_weight = 0.2

hump_score = ((PSD_HumpbackDB*s_weights) + (mfcc_hump*mfcc_weights) + (Mag_HumpbackDB*mag_weight))*100 
sperm_score = ((PSD_SpermDB*s_weights) + (mfcc_sperm *mfcc_weights) + (Mag_SpermWhaleDB*mag_weight))*100
blue_score = ((PSD_BlueDB*s_weights) + (mfcc_blue*mfcc_weights)+ (Mag_BlueWhaleDB*mag_weight))*100
#-----------------------------------------------------------------------------------
#if case
distance_input = peak_freq(input_file)
if distance_input >= 2000:
    sperm_score = sperm_score * 1.2 #score weights
elif 2000>distance_input >=600:
    hump_score = hump_score*1.2
else: 
    blue_score = blue_score*1.2

print(f"********************************************")
print(f"            FINAL SCORE")
print(f"********************************************")
print(f"-----------Magnitude Score----------")
print(f"Blue Whale Magnitude score = {Mag_BlueWhaleDB}")
print(f"SpermWhale Magnitude score ={Mag_SpermWhaleDB}")
print(f"Humpback Magnitude score = {Mag_HumpbackDB}")
print(f"-----------PSD score----------------")
print(f"humpback psd similarity = {PSD_HumpbackDB}")
print(f"sperm psd similarity = {PSD_SpermDB}")
print(f"blue psd similarity = {PSD_BlueDB}")
print(f"---------mfcc score-----------------")
print(f"humpback MFCC comparison = {mfcc_hump}")
print(f"Sperm  MFCC comparison = {mfcc_sperm}")
print(f"blue MFCC comparison = {mfcc_blue}")
print(f"-----------Score--------------------")
print(f"humpback score = {round(hump_score,3)}%")
print(f"sperm score = {round(sperm_score,3)}%")
print(f"blue score = {round(blue_score,3)}%")
