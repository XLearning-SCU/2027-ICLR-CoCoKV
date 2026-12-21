import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import json
import glob

FOLDER_PATH = "./results_needle/results/LlaMA3_cocokv_64_test_1/"
MODEL_NAME = "llama_3_8b_instruct"
PRETRAINED_LEN=33000
SHOW_X_AXIS = False
GRID_LINEWIDTH = 0.05
# GRID_LINECOLOR = '#C0C0C0'
GRID_LINECOLOR = "#808080"


def main():
    # Path to the directory containing JSON results
    folder_path = FOLDER_PATH
    if("/" in folder_path):
        model_name = folder_path.split("/")[-2]
    else: model_name = MODEL_NAME
    print("model_name = %s" % model_name)

    # Using glob to find all json files in the directory
    json_files = glob.glob(f"{folder_path}*.json")


    # List to hold the data
    data = []

    # Iterating through each file and extract the 3 columns we need
    for file in json_files:
        with open(file, 'r') as f:
            json_data = json.load(f)
            # Extracting the required fields

            document_depth = json_data.get("depth_percent", None)
            context_length = json_data.get("context_length", None)
            # score = json_data.get("score", None)
            model_response = json_data.get("model_response", None).lower()
            needle = json_data.get("needle", None).lower()
            expected_answer = "eat a sandwich and sit in Dolores Park on a sunny day.".lower().split()
            score = len(set(model_response.split()).intersection(set(expected_answer))) / len(set(expected_answer))
            # Appending to the list
            data.append({
                "Document Depth": document_depth,
                "Context Length": context_length,
                "Score": score
            })

    # Creating a DataFrame
    df = pd.DataFrame(data)

    locations = list(df["Context Length"].unique())
    locations.sort()
    for li, l in enumerate(locations):
        if(l > PRETRAINED_LEN): break
    pretrained_len = li

    print(df.head())
    print("Overall score %.3f" % df["Score"].mean())

    pivot_table = pd.pivot_table(df, values='Score', index=['Document Depth', 'Context Length'], aggfunc='mean').reset_index() # This will aggregate
    pivot_table = pivot_table.pivot(index="Document Depth", columns="Context Length", values="Score") # This will turn into a proper pivot
    pivot_table.iloc[:5, :5]

    # Create a custom colormap. Go to https://coolors.co/ and pick cool colors
    cmap = LinearSegmentedColormap.from_list("custom_cmap", ["#F0496E", "#EBB839", "#0CD79F"])

    # Create the heatmap with better aesthetics
    f = plt.figure(figsize=(38, 8))  # Can adjust these dimensions as needed
    heatmap = sns.heatmap(
        pivot_table,
        vmin=0, vmax=1,
        cmap=cmap,
        square=True,
        cbar_kws={'label': 'Score', 'pad': 0.01},
        linewidths=GRID_LINEWIDTH,  # Adjust the thickness of the grid lines here
        linecolor=GRID_LINECOLOR,  # Set the color of the grid lines
        linestyle='--'
    )


    # More aesthetics
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label('Score', fontsize=36)
    plt.ylabel('Depth Percent', fontsize=36)  # Y-axis label
    if SHOW_X_AXIS:
        plt.xlabel('Token Limit', fontsize=36)  # X-axis label
        plt.xticks(rotation=45, fontsize=18)  # Rotates the x-axis labels to prevent overlap
    else:
        heatmap.set_xlabel("")
        heatmap.set_xticks([])
        heatmap.tick_params(axis='x', bottom=False, top=False, labelbottom=False)
    plt.yticks(rotation=0, fontsize=18)  # Ensures the y-axis labels are horizontal
    # Add a vertical line at the desired column index
    plt.axvline(x=pretrained_len + 0.8, color='white', linestyle='--', linewidth=4)
    plt.tight_layout()  # Fits everything neatly into the figure area
    f.canvas.draw()
    heatmap_pos = heatmap.get_position()
    colorbar_pos = colorbar.ax.get_position()
    colorbar.ax.set_position([
        colorbar_pos.x0, heatmap_pos.y0, colorbar_pos.width, heatmap_pos.height
    ])

    save_path = "./results_needle/img/%s.pdf" % model_name
    print("saving at %s" % save_path)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.05)


if __name__ == "__main__":
    main()
