import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def create_heatmap(data_path, output_path):
    """Creates a congestion heatmap from the simulation data."""
    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        # Add custom parsing to find the problematic line
        with open(data_path, 'r') as f:
            for i, line in enumerate(f):
                try:
                    pd.read_csv(pd.io.common.StringIO(line))
                except Exception as e2:
                    print(f"Error on line {i+1}: {line.strip()}")
                    print(f"Parser error: {e2}")
                    return

    heatmap_data = df.pivot_table(index='road_id', columns='step', values='congestion')

    plt.figure(figsize=(20, 10))
    sns.heatmap(heatmap_data, cmap="YlOrRd")
    plt.title("Congestion Heatmap")
    plt.xlabel("Simulation Step")
    plt.ylabel("Road ID")
    plt.savefig(output_path)

if __name__ == "__main__":
    create_heatmap("build/congestion_data.csv", "build/congestion_heatmap.png")
