import numpy as np
import pandas as pd
import os

def generate_waveform(frequency, rms_value, duration, cap=None):
    time = np.linspace(0, duration, num=1000)
    peak_value = rms_value * np.sqrt(2)
    waveform = peak_value * np.sin(2 * np.pi * frequency * time)
    if cap is not None:
        waveform = np.clip(waveform, -cap, cap)

    return waveform


def generate_dataset(num_samples=100):
    data = []
    labels = []

    for _ in range(num_samples):
        frequency = np.random.uniform(50, 70)      
        rms_value = np.random.uniform(110, 130)   
        duration = 1                            
        waveform = generate_waveform(frequency, rms_value, duration)
        data.append(waveform)
        labels.append('sine_wave')
        zero_waveform = np.zeros_like(waveform)
        data.append(zero_waveform)
        labels.append('zero_wave')
        cap = np.random.uniform(130, 170)        
        waveform = generate_waveform(frequency, rms_value, duration, cap=cap)
        data.append(waveform)
        labels.append('capped_wave')

    data = np.array(data)
    labels = np.array(labels)

    return data, labels


def save_to_csv(data, labels):
    if not os.path.exists('waveform_data'):
        os.makedirs('waveform_data')
    for i in range(len(data)):
        filename = f'waveform_data/waveform_{i}.csv'
        waveform_data = data[i]
        label = labels[i]
        df = pd.DataFrame({
            'Voltage (V)': waveform_data,
            'Label': [label] * len(waveform_data)
        })

        df.to_csv(filename, index=False)

    print(f"{len(data)} csv file printed in the folder 'waveform_data/'.")



def main():
    num_samples = 100 
    data, labels = generate_dataset(num_samples)
    save_to_csv(data, labels)
    print(f"Generated {num_samples * 3} waveforms and saved to 'waveform_data' directory.")

if __name__ == "__main__":
    main()




