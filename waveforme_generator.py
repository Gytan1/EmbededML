import numpy as np
import matplotlib.pyplot as plt
import csv


def generate_waveform(frequency, rms_value, duration):
    time = np.linspace(0, duration, num=1000)  
    peak_value = rms_value * np.sqrt(2)      
    waveform = peak_value * np.sin(2 * np.pi * frequency * time)  

    return time, waveform

def plot_waveforme(time,waveform):
    plt.figure(figsize=(10,4))
    plt.plot(time,waveform)
    plt.title("AC Waveform")

    plt.xlabel("Time (sec)")
    plt.ylabel("Voltage (v)")
    plt.grid(True)
    plt.show()
def save_csv(time,waveform,filename='waveform.csv'):
    with open(filename,mode='w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(["Time (s)","Voltage (v)"])
        for t,v in zip(time,waveform):
            writer.writerow([t,v])
    print(f'Data saved to {filename}')

def save_power_outage_csv(time, filename):
    zero_waveform = np.zeros_like(time)
    save_csv(time, zero_waveform, filename)


def cap_waveform(waveform, cap_value=150):
    capped_waveform = np.clip(waveform, -cap_value, cap_value)
    return capped_waveform




def main():
    frequency = float(input("Enter the frequency (Hz): "))
    rms_value = float(input("Enter the RMS value (V): "))
    duration = float(input("Enter the duration (s): "))

    time, waveform = generate_waveform(frequency, rms_value, duration)
    plot_waveforme(time, waveform)
    save_csv(time,waveform,'waveform.csv')
    save_power_outage_csv(time,'power_outage.csv')

    capped_waveform = cap_waveform(waveform)
    plot_waveforme(time, capped_waveform)
    save_csv(time, capped_waveform, 'waveform-capped.csv')

if __name__ == "__main__":
    main()


