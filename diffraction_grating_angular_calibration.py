from wavelength_calibrator import WavelengthCalibrator
from scipy.ndimage import binary_opening, distance_transform_edt
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy.spatial import distance_matrix
import matplotlib.pyplot as plt
import numpy as np
import h5py 

# Perform a min-max normalization
def Min_Max_Normalization(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

# Returns the most intense pixel along the x-axis
def Get_Brightest_Px(data):
    averaged_data = np.mean(data, axis = 0)
    Px_max = np.argmax(averaged_data)
    return Px_max

def Get_Brightest_Py(input_path):
    wavelength, intensity = Get_Raw_Data(input_path)
    intensity = Min_Max_Normalization(intensity)
    
    averaged_data = np.mean(intensity, axis = 1)
    return np.argmax(averaged_data)

def Plot_Diffraction_Centers(input_file_path, final_blob_centers, normal, slope, pixel_band, angular_band):
    # Plot the total data
    full_wavelength, full_intensity = Get_Raw_Data(input_file_path)
    full_intensity = Min_Max_Normalization(full_intensity)
    
    Px_Max = Get_Brightest_Px(full_intensity)
    intensity = full_intensity[pixel_band, Px_Max-15:Px_Max+15]
    wavelength = full_wavelength[Px_Max-15:Px_Max+15]
    
    fig, ax = plt.subplots(figsize=(15, 12), dpi = 150)
    
    # Use a log-scale or adjust vmin/vmax to see faint higher orders
    im = ax.imshow(intensity, cmap='magma', origin='lower', aspect='auto', extent=[wavelength[0],wavelength[-1],angular_band[0],angular_band[-1]])
    cbar = plt.colorbar(im, ax = ax)
    cbar.set_label('Normalized Intensity',fontsize = 20, labelpad = 15)
    cbar.ax.tick_params(labelsize = 16)
    cbar.outline.set_visible(False)

    i = 0
    for blob in final_blob_centers:
        x, y = blob['x0'], blob['y0']
        wl_x = full_wavelength[round(x)]
        angle_y_actual = Diffraction_Grating_Equation(blob['m'], 632.8e-9)
        angle_y_fit = (y - normal) * slope
        
        # Draw a green cross at the actual cluster center, a red cross at the fitted center
        if i == 0:
            ax.scatter(wl_x, angle_y_actual, color='green', marker='+', s=150, linewidth=2, label = 'actual')
            ax.scatter(wl_x, angle_y_fit, color='red', marker='+', s=150, linewidth=2, label = 'fit')
        else: 
            ax.scatter(wl_x, angle_y_actual, color='green', marker='+', s=150, linewidth=2)
            ax.scatter(wl_x, angle_y_fit, color='red', marker='+', s=150, linewidth=2)
        i += 1

    ax.set_xlabel('Wavelength (nm)', fontsize = 18)
    ax.set_ylabel('Angle (Deg)', fontsize = 18)
    ax.tick_params(direction = 'in', axis = 'both', top = True, right = True, labelsize = 14)
    plt.legend()
    
    #plt.savefig('C:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/Reflectance_Measurements/Plots/angular_calibration/py_angle_fits/angular_fit_overlayed_onto_intensity_data.png', dpi = 300)
    
    plt.show()

# Opens the hdf5 file and returns the raw data
def Get_Raw_Data(file_name, Px_max = 6248):
    intensity_data = None
    wavelength_data = None
    with h5py.File(file_name, 'r') as f:
        # Get the 2-D Raw Data
        raw_data = np.array(f['raw_data'])
        
        # Check that the background was subtracted
        isBackgroundSubtracted = f.attrs['background_subtraction_applied']
        if not isBackgroundSubtracted:
            print("Background was not subtracted")
            
        # Check if the data is saturated
        if np.max(raw_data >= 65000):
            print("Warning Overflow may Have Occurred")
        
        # Get the Calibration Parameters
        Pc = f.attrs["central_pixel"]
        Dv = f.attrs["deviation_angle (rads)"]
        gamma = f.attrs["tilt_angle (rads)"]
        lambda_c = f.attrs["central_wavelength (nm)"]
        
    # Utilize the wavelength calibrator to convert each x-axis pixel to a wavelength
    pixels = np.arange(0, Px_max, 1)
    calibrator = WavelengthCalibrator()
    calibrator.Set_Free_Parameters({'Pc': Pc, 'Dv': Dv, 'gamma': gamma, 'lambda_c': lambda_c})
    wavelength_data = calibrator.Get_Calibrated_Wavelength_From_Pixel(pixels)
    
    # Convert the pixel intensity from a raw value to one normalized by the maximum value possible for a 16-bit camera
    intensity_data = calibrator.Process_Pixel_Intensity(raw_data)

    return wavelength_data, np.squeeze(intensity_data)
    
# Determine the band of pixels and corresponding angles we could theoretically expect signal from 
def Determine_Max_Theoretical_Reflectance_Band(numerical_aperture, slope, normal):
    # The max angle is given by n_i * sin(theta_max) = NA
    # n_i is the refractive index of the initial medium, theta_max is the maximum angle that passes through the aperture, NA is the numerical aperture
    # n_i = 1 (Air) so theta_max = arcsin(NA)
    max_angle = np.rad2deg(np.arcsin(numerical_aperture))
    
    # Determine the max pixel relative to normal which corresponds to this maximum angle utilizing our fit P = A/m 
    # P = Y-axis pixel, A = angle, m = pixel_per_angle (slope from fit)
    max_pixel_relative_to_normal = int(max_angle/slope)
    
    # Because we can have positive and negative angles, the band of pixels which can theoretically detect signal goes from 
    # The negative of the max pixel to 0 to the positive of the max pixel
    pixel_band = np.arange(-max_pixel_relative_to_normal, max_pixel_relative_to_normal + 1, 1)
    
    # Multiply the pixel band by the pixel_per_angle to determine the angular band, the angle corresponding to each pixel
    angular_band = pixel_band * slope
    
    # Add the normal to the pixel band to go from the normal coordinate being the origin to the natural pixel coordinates of the camera
    pixel_band += normal
    
    return pixel_band, angular_band

# G = 0.1 lines/micrometer
# G = 0.1 lines/meter * 10^6
# The grating equation assuming incident light is normal
def Diffraction_Grating_Equation(m, wavelength, G = 0.1e6):
    beta = np.rad2deg(np.arcsin((m*wavelength*G)))
    return beta

def Compute_R_Squared(x, y, y_fit):
    y_bar = np.mean(y)
    return 1 - np.sum((y-y_fit)**2) / np.sum((y-y_bar)**2)
    
# Determine the the change in angle as a function of y-axis pixel
def Pixel_Per_Angle_Fit(diffraction_centers, diffraction_orders, wantPlot):
    # Get the angle corresponding to each diffraction order
    angles = []
    for m in diffraction_orders:
        angles.append(Diffraction_Grating_Equation(m, 632.8e-9))
    angles = np.array(angles)
    
    # Fit a linear regression line to the y-axis pixels for each diffraction order centers and their corresponding angle
    slope, intercept = np.polyfit(diffraction_centers, angles, 1) #np.sum(diffraction_centers * angles) / np.sum(diffraction_centers**2)
    # Compute the fit for the angles
    angle_fit = slope * diffraction_centers + intercept
    
    # Compute the R^2 value
    R = Compute_R_Squared(diffraction_centers, angles, angle_fit)
    
    # If a plot is desired, plot the linear fit
    if wantPlot:
        plt.figure(figsize=(10, 7), dpi=120)
        plt.scatter(diffraction_centers, angles, color = 'red', s = 30)
        plt.plot(diffraction_centers, angle_fit, linewidth=0.7, color = 'k', linestyle = '--')
        
        plt.xlabel(rf"$P_y$", fontsize = 20)
        plt.ylabel(rf"$\theta$ (deg)", fontsize = 20)
        plt.xticks(fontsize = 16)
        plt.yticks(fontsize = 16)
        
        ax = plt.gca()
        ax.tick_params(direction = 'in', length = 6, width = 1, top = True, right = True, labeltop = False, labelright = False)
    
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        
        # Add text for the slope intercept and R^2 value respectively
        ax = plt.gca()
        ax.text(0.05, 0.95,rf"$\theta$ = {slope:.5f}$P_y$ + {intercept:.5f}",transform=ax.transAxes,fontsize=16,verticalalignment='top',bbox=dict(facecolor='white', alpha=0.7))
        ax.text(0.05, 0.85,f"$R^2$ = {R:.6f}",transform=ax.transAxes,fontsize=16,verticalalignment='top',bbox=dict(facecolor='white', alpha=0.7))
        
        #plt.savefig('C:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/Reflectance_Measurements/Plots/angular_calibration/py_angle_fits/diffraction_grating_angular_fit.png')
    
        plt.show()
        
    return slope
    
# Compute a watershed transform which works as follows:
# Step 1:   Turn all points which are below the intensity threshold to 0s and the anything above to a 1
# Step 2:   Compute a binary opening which consists of an erosion and dilation.
# Step 2a:  Erosion slides a small structuring element such as a 3 x 3 box all with value 1 over the intensity data. 
#           Let the original intensity matrix be I and let the structuring element be S. Then if the center of S is superimposed onto each
#           pixel of I and the center and surrounding pixels are all value 1 (matching S) then we keep the pixel in I. We denote an erosion as E(I)|S
#           Example:
#               0 0 0 1 1 1 0 0 0       1 1 1            0 0 0 0 0 0 0 0 0
#           I = 0 0 1 1 1 1 1 0 0   S = 1 1 1   E(I)|S = 0 0 0 0 1 0 0 0 0
#               0 0 1 1 1 1 1 0 0       1 1 1            0 0 0 0 1 0 0 0 0
#               0 0 0 1 1 1 0 0 0                        0 0 0 0 0 0 0 0 0
# Step 2b: Dilation slides the same structuring element back over the eroded matrix, E(I)|S. Wherever there is a 1, overlay S onto E(I)|S. 
#          We denote a dilation as D(E(I))|S
#          Example: 
#                  0 0 0 1 1 1 0 0 0
#     D(E(I))|S =  0 0 0 1 1 1 0 0 0    Notice that the binary opening (Erosion + Dilation) removes the fringes of the structure. 
#                  0 0 0 1 1 1 0 0 0    This helps separate clusters which are close together and separated by small bridges
#                  0 0 0 1 1 1 0 0 0
# Step 3: Compute a distance map. To do so, compute how many pixels away from a 0 each 1 is
# Step 4: Determine the seeds which represent each cluster. To do this, find peaks in the distance map and give each peak a label
# Step 5: Invert the distance map so that the seeds become the lowest points
# Step 6: Perform the watershed transform. The 0s (infinities in inverted map) are sources of "water" which flow towards the closest seed.
#         This "water" spreads out towards the seed and the spread of all the "water" heading towards a seed determines each cluster
#         The "water" is represented by the label of the seed. It spreads towards all nearby pixels with a lower inverse distance
#         on the inverse distance map until the seed is reached.
def Watershed_Transform(intensity, intensity_threshold = 0.02, peak_threshold = 0.05, min_distance = 13, num_opens = 3):
    # First we threshold the data utilizing the binary opening function from scipy
    # This erodes some data with each threshold iteration and also dilates data to help separate the diffraction orders
    mask = intensity > intensity_threshold
    
    clean_mask = binary_opening(mask, iterations = num_opens)
    
    # Compute a distance map from the data above the threshold to the masked region (data below the threshold)
    distance_map = distance_transform_edt(clean_mask)
    
    # Utilize a peak finding algorithms to determine local maxima in the distance map, these will be the seeds for the watershed algorithm 
    coords = peak_local_max(distance_map, min_distance = min_distance, labels = clean_mask, threshold_rel = peak_threshold)
    
    # Each local max becomes a seed, we give each seed a label here
    seeds = np.zeros_like(distance_map, dtype=int)
    for i, (y, x) in enumerate(coords, start=1):
        seeds[y, x] = i
        
    # Create an inverted distance map, the water falls into the valleys, this determines the labels
    inverted_distance_map = -distance_map
    labels = watershed(inverted_distance_map, seeds, mask = clean_mask)
    
    return labels

# To determine the cluster centers, compute the COM of the intensity of each cluster
def Fit_Intensity_Clusters_COM(intensity, label_map):
    blob_centers = []
    labels = np.unique(label_map)
    height, width = intensity.shape
    for label in set(labels):
        # Skip noise
        if label == 0: 
            continue 

        # 1. Isolate pixels in this cluster
        mask = label_map == label
        if np.sum(mask) == 1:
            label_map[label_map == label] = 0
            continue
        
        Y, X = np.where(mask)
        I = intensity[mask]
        
        # Background subtraction
        background = np.percentile(I, 10)

        I = I - background
        I[I < 0] = 0

        # Threshold the lowest intensity fringes
        threshold_fraction = 0.1
        keep = I > threshold_fraction * np.max(I)

        X = X[keep]
        Y = Y[keep]
        I = I[keep]
        
        # Compute the center of mass of the intensity
        X_COM = np.sum(X * I)/np.sum(I) 
        Y_COM = np.sum(Y * I)/np.sum(I)
        
        # Ensure that the determined center of mass is within the bounds of the pixel array
        # If it is, append the current cluster label, center positions, and lower and upper bounds to the cluster (blob) information
        if X_COM < 0 or X_COM > width:
            continue
        elif Y_COM < 0 or Y_COM > height:
            continue
        else:
            blob_centers.append(({'label': label,'x0': X_COM, 'y0': Y_COM, 'y_upper': np.max(Y), 'y_lower': np.min(Y)}))
        
    return blob_centers

# If a cluster is located within another cluster, merge the clusters together
def Merge_Internal_Blobs(blob_centers, label_map):
    # Get the center, upper bound, lower bound, and label of each cluster
    y_centers = []
    y_uppers = []
    y_lowers = []
    labels = []
    for b in blob_centers:
        if b['label'] == 0:
            continue
        labels.append(b['label'])
        y_centers.append(b['y0'])
        y_uppers.append(b['y_upper'])
        y_lowers.append(b['y_lower'])
    labels = np.array(labels)
    y_centers = np.array(y_centers)
    y_uppers = np.array(y_uppers)
    y_lowers = np.array(y_lowers)
        
    # Create a set to hold merged cluster labels. If we loop onto a label that has already been merged, skip it
    merged_labels = set()
    for i in range(0, len(labels)):
        current_label = labels[i]
        if current_label in merged_labels:
            continue
        
        # Get the upper and lower bounds of the current cluster
        current_upper_bound = y_uppers[i]
        current_lower_bound = y_lowers[i]
        
        # We are looking for clusters whose center is within the range of the upper and lower bounds of the current cluster
        # We filter out matches of the current cluster by requesting that the label is different from the current label
        mask = (y_centers < current_upper_bound) & (y_centers > current_lower_bound) & (labels != current_label)
        internal_blob_labels = labels[mask]
        
        # If a match is found, set the matching label to the current label to merge the cluster
        # Update the fact that this cluster is now merged so we skip it later if the label is looped over
        if len(internal_blob_labels) > 0:
            label_map[np.isin(label_map, internal_blob_labels)] = current_label
            for internal_label in internal_blob_labels:
                merged_labels.add(internal_label)

    return label_map


def Merge_Close_Blobs(blob_centers, label_map, distance_threshold = 20):
    # Get the labels and the XY-coordinates of each cluster center
    center_coords = []
    labels = []
    for b in blob_centers:
        if b['label'] == 0:
            continue
        labels.append(b['label'])
        center_coords.append((b['x0'], b['y0']))
    center_coords = np.array(center_coords)
    
    # Compute a distance between each cluster
    distance_map = distance_matrix(center_coords, center_coords)

    # If two clusters have a distance between them that is below the distance threshold, they are considered one cluster so merge them
    for i in range(len(distance_map)):
        for j in range(i+1, len(distance_map)):
            if distance_map[i,j] <= distance_threshold:
                label_map[label_map == labels[j]] = labels[i]
    return label_map
    
def Calibrate_Angles_2D(file_path, intensity_threshold, distance_threshold = 20, peak_threshold = 0.05, min_distance = 13, num_opens = 3, bounds = None):
    # Get the data and normalize it to make analysis easier
    wavelength, full_intensity = Get_Raw_Data(file_path)
    full_intensity = Min_Max_Normalization(full_intensity)
    
    # Subset the data so we only analyze the x-axis pixels which contain signal from the diffraction measurements
    # We get the brightest pixel along the x-axis and look at a window 15 pixels away in each direction from the brightest pixel
    Px_Max = Get_Brightest_Px(full_intensity)
    intensity = full_intensity[:, Px_Max-15:Px_Max+15]
    
    # Check for any bounds inputted, if any subset the y-axis of the intensity by the respective bound
    bound_correction = 0
    if bounds is not None:
        bound_type = bounds['type']
        bound = bounds['val']
        
        if bound_type == 'min':
            intensity = intensity[0:bound, :]
        elif bound_type == 'max':
            intensity = intensity[bound + 1:, :]
            bound_correction = bound
    
    # Compute a watershed transform to get an initial estimate for the pixel clusters corresponding to each diffraction order
    # Fit the center of mass of the intensity to get the center of each cluster
    # Then merge any clusters which are within another cluster 
    # Also merge any clusters which are close enough within some threshold to be considered 1 cluster
    # After the mergine, compute the cluster centers again through a center of intensity fit
    label_map = Watershed_Transform(intensity, intensity_threshold, peak_threshold, min_distance, num_opens)
    blob_centers = Fit_Intensity_Clusters_COM(intensity, label_map)
    label_map = Merge_Internal_Blobs(blob_centers, label_map)
    label_map = Merge_Close_Blobs(blob_centers, label_map, distance_threshold)      
    final_blob_centers = Fit_Intensity_Clusters_COM(intensity, label_map)
    
    #print(f"Precisely located {len(final_blob_centers)} centers.")
    xy_center_positions = []
    for blob in final_blob_centers:
        # Correct for the fact that we subset the data around the diffraction order
        blob['x0'] += (Px_Max-15)
        
        # Correct for the fact that we subset the data by cutting at some bound
        if bounds is not None:
            blob['y0'] += bound_correction
                
        # Append the corrected xy-center positions
        xy_center_positions.append((blob['x0'], blob['y0']))
    
    # Get the coords for non-background labels which 
    y_coords, x_coords = np.where(label_map > 0)
    
    # Correct for the fact that we subset the data by cutting at some bound
    if bounds is not None:
        y_coords += bound_correction
    
    return xy_center_positions, (np.min(y_coords), np.max(y_coords))

def Calibration_Hub(intensity_input_file_path, numerical_aperture, wantPlot = False):    
    # The smallest orders are the most intense so calibrate to them first
    # Then the y-pixels below and above the smallest orders are the regions we will fit to the larger orders
    small_order_coordinates, bounds = Calibrate_Angles_2D(intensity_input_file_path, intensity_threshold = 0.02, distance_threshold = 50, peak_threshold = 0.1, min_distance = 13, num_opens = 3, bounds = None)
    min_bound = {'type': 'min', 'val': bounds[0]}
    max_bound = {'type': 'max', 'val': bounds[1]}

    # Calibrate the larger orders now that we have bounds from the smaller orders
    negative_large_order_coordinates, bounds = Calibrate_Angles_2D(intensity_input_file_path, intensity_threshold = 0.01, distance_threshold = 50, peak_threshold = 0.1, min_distance = 13, num_opens = 3, bounds = min_bound)
    positive_large_order_coordinates, bounds = Calibrate_Angles_2D(intensity_input_file_path, intensity_threshold = 0.01, distance_threshold = 50, peak_threshold = 0.1, min_distance = 13, num_opens = 3, bounds = max_bound)
    
    # Combine all the coordinates together
    all_coordinates = np.concatenate((negative_large_order_coordinates, small_order_coordinates, positive_large_order_coordinates))

    # Get the y-axis center coordinates only from the coordinate list, then sort by y-axis pixel
    # The center coordinate becomes the zeroth order. Then we split into the negative angles (Below zeroth order) and positive angles (Above zeroth order)
    centers = []
    for c in all_coordinates:
        centers.append(c[-1])
        
    # Sort the array, the normal pixel is the pixel which corresponds to the 0th order which is the most intense portion of the diffraction spectrum
    # Subtract all pixels by the normal so that the fit is zeroed. This way the slope-intercept is minimized and easier to analyze quality of fit.
    brightest_Py = Get_Brightest_Py(intensity_input_file_path)
    centers = np.sort(np.array(centers))
    normal_idx = np.argmin(np.abs(centers - brightest_Py))
    normal = round(centers[normal_idx])
    centers -= normal
    
    # Get the diffraction orders which correspond to each center
    diffraction_orders = np.zeros(len(centers))
    
    # Assign positive orders
    for i in range(normal_idx + 1, len(centers)):
        diffraction_orders[i] = diffraction_orders[i - 1] + 1

    # Assign negative orders
    for i in range(normal_idx - 1, -1, -1):
        diffraction_orders[i] = diffraction_orders[i + 1] - 1

    # Fit both the negative (lower) angles and the positive (upper) angles as a function of y-axis pixel
    pixel_per_angle = np.abs(Pixel_Per_Angle_Fit(centers, diffraction_orders, wantPlot))
    
    # Get the pixels and corresponding angles that correspond to the max possible theoretical band measurable for a given normal and numerical aperture
    pixel_band, angular_band = Determine_Max_Theoretical_Reflectance_Band(numerical_aperture, pixel_per_angle, normal)
    
    # Map each y-axis pixel (In natural coordinates not normal centered) to its diffraction order and angle
    center_to_angle_map = {}
    for i in range(0, len(centers)):
        center_to_angle_map[centers[i] + normal] = diffraction_orders[i]
    
    # Get the X-Y positions for the diffraction order centers for the plotting
    blob_centers = []
    for c in all_coordinates:
        blob_centers.append({'x0': c[0], 'y0': c[-1], 'm': center_to_angle_map[c[-1]]})
    
    # Plot the fit on top of the raw intensity data if desired
    if wantPlot:
        Plot_Diffraction_Centers(intensity_input_file_path, blob_centers, normal, pixel_per_angle, pixel_band, angular_band)
    
    return pixel_band, angular_band

#intensity_input_file_path = 'C:/Users/dm223/OneDrive/Documents/Qt/ASI_Camera/data/standard_capture/Grating_Angular_Calibration/05_13_2026/measurement_set_2/name_100_exposure_date_2026_05_13_time_14_20_06.hdf5'
#intensity_input_file_path = 'C:/Users/dm223/OneDrive/Documents/Qt/ASI_Camera/data/standard_capture/Grating_Angular_Calibration/05_16_2026/full_closed_measurement/name_laer_250_exposure_date_2026_05_16_time_03_53_28.hdf5'

#NUMERICAL_APERTURE = 0.41
#pixel_band, angular_band = Calibration_Hub(intensity_input_file_path, NUMERICAL_APERTURE, True)
