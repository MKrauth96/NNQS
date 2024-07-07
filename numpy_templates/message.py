import numpy as np
import matplotlib.pyplot as plt
import os

def plot_data_from_folder(folder_path):
    '''Function to plot Energy and Magnetization from dataset'''

    # Get list of all .npz files in the folder
    npz_files = [f for f in os.listdir(folder_path) if f.endswith('.npz')]

    for file_name in npz_files:
        file_path = os.path.join(folder_path, file_name)
        data = np.load(file_path)

        # Extract filename and remove extension
        filename = os.path.basename(file_path).replace('.npz', '')

        # Dictionary to map parameter abbreviations to full forms
        param_map = {
            'n_v': 'Number of sites',
            'Delta': 'Delta',
            'alpha': 'Number of hidden units',
            'n_samples': 'Number of samples ',
            'n_therm': 'Thermalization number ',
            'lr': 'Learning rate'
        }

        # Convert filename to a more readable format
        title_params = filename.replace("=", " = ").split(",")
        formatted_title_params = []

        for param in title_params:
            key, value = param.split(" = ")
            # Convert lr to scientific notation if needed
            if key == 'lr' and float(value) < 0.01:
                value = f"{float(value):.0e}"
            full_form = param_map.get(key, key)
            formatted_title_params.append(f"{full_form} = {value}")

        title = "\n".join(formatted_title_params)

        # Create a figure and two subplots
        plt.figure(figsize=(12, 6))

        # Plot mags on the first subplot
        plt.subplot(1, 2, 1)
        plt.plot(data['mags'])
        # plt.hlines(data['final_mag'], xmin=0, xmax=len(data['mags']), color='red', label='Final Magnetization')
        plt.hlines(data['ed_mag'], xmin=0, xmax=len(data['mags']), color='green', label='Theoretical Value')
        plt.title("Magnetization", fontsize=14)
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel("Magnetization", fontsize=12)
        plt.legend()
        plt.grid(True)

        # Plot energies on the second subplot
        plt.subplot(1, 2, 2)
        plt.plot(data['energies'])
        # plt.hlines(data['final_energy'], xmin=0, xmax=len(data['energies']), color='red', label='Final Energy')
        plt.hlines(data['ed_energy'], xmin=0, xmax=len(data['energies']), color='green', label='Theoretical Value')
        plt.title("Energies", fontsize=14)
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel("Energy", fontsize=12)
        plt.legend()
        plt.grid(True)

        # Add overall title from the filename with justified alignment
        plt.suptitle(title, fontsize=16, horizontalalignment='right')

        # Adjust layout to prevent overlap
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        # Save the plot to the specified location
        save_plots_folder = os.path.join(folder_path, "Plots")
        os.makedirs(save_plots_folder, exist_ok=True)  # Create the folder if it doesn't exist
        save_path = os.path.join(save_plots_folder, f"{filename}.png")
        plt.savefig(save_path)

        plt.close()  # Close the figure to free up memory

    print(f"Plots saved in: {save_plots_folder}")


def aggregate_data_from_folder(folder_path, save_path):
    '''Function to aggregate the individual datasets into one dataset'''
    # Get list of all .npz files in the folder
    npz_files = [f for f in os.listdir(folder_path) if f.endswith('.npz')]

    # Initialize dictionaries to hold the aggregated data
    aggregated_data = {
        'file_names': [],
        'energies': [],
        'energy_errs': [],
        'mags': [],
        'mag_errs': [],
        'final_energies': [],
        'final_energy_errs': [],
        'final_mags': [],
        'final_mag_errs': [],
        'ed_energies': [],
        'ed_mags': [],
        'Deltas': [],
        'n_vs': [],
        'alphas': [],
        'n_samples': [],
        'lrs': [],
        'training_times': []
    }

    # Iterate through each .npz file and extract the data
    for file_name in npz_files:
        file_path = os.path.join(folder_path, file_name)
        data = np.load(file_path)
        
        # Extract the filename without extension
        filename = os.path.basename(file_path).replace('.npz', '')

        # Append data to the aggregated lists
        aggregated_data['file_names'].append(filename)
        aggregated_data['energies'].append(data['energies'])
        aggregated_data['energy_errs'].append(data['energy_errs'])
        aggregated_data['mags'].append(data['mags'])
        aggregated_data['mag_errs'].append(data['mag_errs'])
        aggregated_data['final_energies'].append(data['final_energy'])
        aggregated_data['final_energy_errs'].append(data['final_energy_err'])
        aggregated_data['final_mags'].append(data['final_mag'])
        aggregated_data['final_mag_errs'].append(data['final_mag_err'])
        aggregated_data['ed_energies'].append(data['ed_energy'])
        aggregated_data['ed_mags'].append(data['ed_mag'])
        aggregated_data['Deltas'].append(data['Delta'])
        aggregated_data['n_vs'].append(data['n_v'])
        aggregated_data['alphas'].append(data['alpha'])
        aggregated_data['n_samples'].append(data['n_samples'])
        aggregated_data['lrs'].append(data['lr'])
        aggregated_data['training_times'].append(data['t_train'])

    # Save the aggregated data to a new .npz file
    # Flattening lists of arrays into separate arrays in the npz file
    np.savez(save_path,
             file_names=np.array(aggregated_data['file_names']),
             energies=np.array(aggregated_data['energies'], dtype=object),
             energy_errs=np.array(aggregated_data['energy_errs'], dtype=object),
             mags=np.array(aggregated_data['mags'], dtype=object),
             mag_errs=np.array(aggregated_data['mag_errs'], dtype=object),
             final_energies=np.array(aggregated_data['final_energies']),
             final_energy_errs=np.array(aggregated_data['final_energy_errs']),
             final_mags=np.array(aggregated_data['final_mags']),
             final_mag_errs=np.array(aggregated_data['final_mag_errs']),
             ed_energies=np.array(aggregated_data['ed_energies']),
             ed_mags=np.array(aggregated_data['ed_mags']),
             Deltas=np.array(aggregated_data['Deltas']),
             n_vs=np.array(aggregated_data['n_vs']),
             alphas=np.array(aggregated_data['alphas']),
             n_samples=np.array(aggregated_data['n_samples']),
             lrs=np.array(aggregated_data['lrs']),
             training_times=np.array(aggregated_data['training_times']))

    print(f"Aggregated data saved in: {save_path}")

# Call the function with the folder path containing .npz files
folder_path = r"C:\Users\ACER\OneDrive\Documents\MS_Course\Summer_24\AI_Lab\group-l4\numpy_templates\New folder\npz_files\positive_delta"
# plot_data_from_folder(folder_path)

save_path = r"C:\Users\ACER\OneDrive\Documents\MS_Course\Summer_24\AI_Lab\group-l4\numpy_templates\New folder\aggregated_data.npz"
aggregate_data_from_folder(folder_path, save_path)