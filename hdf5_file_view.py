import h5py
import sys
import numpy as np

def print_hdf5_item(name, obj):
    """
    Callback function to print the name and attributes of an HDF5 item.
    This function is designed to be used with h5py's .visititems() method.
    """
    # Determine indentation level from the path depth
    indent = '  ' * name.count('/')
    
    # Get the base name of the item
    basename = name.split('/')[-1] if name != '/' else '/'

    if isinstance(obj, h5py.Dataset):
        # --- It's a Dataset ---
        print(f"{indent}- [Dataset] {basename}")
        print(f"{indent}    Full Path: {name}")
        print(f"{indent}    Shape: {obj.shape}")
        print(f"{indent}    Dtype: {obj.dtype}")
        
        # Optionally, print a small sample of the data
        try:
            # Create a flattened view of the data to sample
            flat_data = obj[...].flatten()
            
            if flat_data.size > 0:
                preview_size = min(5, flat_data.size)
                # Use numpy for consistent string formatting
                sample_preview = np.array2string(
                    flat_data[:preview_size], 
                    precision=4, 
                    suppress_small=True,
                    max_line_width=70
                )
                print(f"{indent}    Preview: {sample_preview}{'...' if flat_data.size > preview_size else ''}")
            else:
                print(f"{indent}    Preview: [Empty Dataset]")
        except (OSError, TypeError, ValueError):
            # Handle cases where data is unreadable, complex (e.g., vlen strings), or empty
            print(f"{indent}    Preview: [Data not previewable]")
            
    elif isinstance(obj, h5py.Group):
        # --- It's a Group ---
        print(f"{indent}+ [Group] {basename}")
        if name != '/':
             print(f"{indent}    Full Path: {name}")
    
    print("") # Add a blank line for readability

def view_hdf5_file(filepath):
    """
    Opens an HDF5 file and prints its structure recursively.
    """
    try:
        with h5py.File(filepath, 'r') as f:
            print(f"Viewing contents of: {filepath}\n")
            print("=" * 60)
            # Start the recursive visit from the root group
            f.visititems(print_hdf5_item)
            print("=" * 60)

    except FileNotFoundError:
        print(f"Error: File not found at '{filepath}'")
    except (OSError, IOError) as e:
        print(f"Error: Could not open file '{filepath}'.")
        print("It may not be a valid HDF5 file or you may lack permissions.")
        print(f"Details: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    # Check if the user provided a file path
    if len(sys.argv) != 2:
        print("\nUsage: python view_hdf5.py <path_to_your_file.hdf5>\n")
        print("Please provide the path to the HDF5 file you want to inspect.")
        sys.exit(1)
        
    file_path = sys.argv[1]
    
    # Check for h5py installation
    try:
        import h5py
        import numpy
    except ImportError:
        print("Error: The 'h5py' and 'numpy' libraries are required.")
        print("Please install them using: pip install h5py numpy")
        sys.exit(1)

    view_hdf5_file(file_path)

