from videoanalyzer import VideoAnalyzer
import matplotlib.pyplot as plt
import math
import math_helpers as mh
import derivation_math as dm
import numpy as np
import cv2
from painter import Painter
import labeled_data_extraction as lde

def curvity(i, m, d):
    return (m * d) / (i + m * (d**2))

def main():
    normal_csv = True
    # video_path = r'A:/Uni hdd/Thesis/DLC/Videos/locust/fps_capped/locust.mp4'
    # csv_path = r'A:/Uni hdd/Thesis/DLC/Videos/locust/fps_capped/model 3/locustDLC_resnet50_More LocustOct25shuffle1_150000.csv'

    # video_path = r'A:/Uni hdd/Thesis/DLC/Videos/locust/fps_capped/26517_1_28.mp4'
    # csv_path = r'A:/Uni hdd/Thesis/DLC/Videos/locust/fps_capped/model 3/26517_1_28DLC_resnet50_More LocustOct25shuffle1_150000.csv'

    # video_path = r'A:/Uni hdd/Thesis/DLC/Videos/crazyant/crazyant.mp4'
    # csv_path = r'A:/Uni hdd/Thesis/DLC/Videos/crazyant/various model/crazyantDLC_resnet50_VariousOct2shuffle1_50000.csv'

    # carpenter ant
    # video_path = r'A:/Uni hdd/Thesis/DLC/Video processing/FTIR-TAU/20250114fellah28/goodFellah002_100Hz/goodFellah100HzMed_26517_1_89.avi'
    # csv_path = r'A:/Uni hdd/Thesis/DLC/Video processing/FTIR-TAU/20250114fellah28/goodFellah002_100Hz/goodFellah100HzMed_26517_1_89DLC_resnet50_yellow antMay7shuffle1_50000.csv'

    # carpenter cropped
    # video_path = r'A:/Uni hdd/Thesis/DLC/Models/Carpenter overfit-Mart-2025-06-08/videos/goodFellah100HzMed_26517_1_89_cropped.avi'
    # csv_path = r'A:/Uni hdd/Thesis/DLC/Models/Carpenter overfit-Mart-2025-06-08/labeled-data/goodFellah100HzMed_26517_1_89_cropped/CollectedData_Mart.csv'
    # normal_csv = False

    # firebug
    # video_path = r"A:/Uni hdd/Thesis/DLC/Videos/locusts2025/4_Locust_17_MMStack.ome.avi"
    # csv_path = r"A:/Uni hdd/Thesis/DLC/Videos/locusts2025/4_Locust_17_MMStack.omeDLC_Resnet50_Locusts 3Dec10shuffle2_snapshot_120.csv"
    # normal_csv = False

    # video_path = r"A:/Uni hdd/Thesis/DLC/wide shot data/videos/Locust4_plaat_21_MMStack.avi"
    # csv_path = r"A:/Uni hdd/Thesis/DLC/wide shot data/labels/Locust4_plaat_21_MMStackDLC_Resnet50_locusts5Jan23shuffle1_snapshot_120.csv"

    video_path = r"A:/Uni hdd/Thesis/DLC/Models/locusts5-Mart-2026-01-23/videos/Locust4_plaat_14_MMStack.avi"
    video_path = r"A:/Uni hdd/Thesis/Locust FTIR/New plate/regular/extra contrast 4_14.avi"
    csv_path = r"A:/Uni hdd/Thesis/DLC/Models/locusts5-Mart-2026-01-23/videos/Locust4_plaat_14_MMStackDLC_Resnet50_locusts5Jan23shuffle1_snapshot_120.csv"

    # base_dir = Path(r"A:\Uni hdd\Thesis\DLC\Models\locusts5-Mart-2026-01-23\videos")
    # output_dir = Path(r"A:\Uni hdd\Thesis\DLC\plotting\robot angle analysis\kappa_per_video_non_closeup")

    normal_csv = True

    analyzer = VideoAnalyzer(video_path, csv_path, normal_csv)

    # insect values in derivation_math.py
    
    if video_path.endswith('26517_1_89.avi') or video_path.endswith('26517_1_89_cropped.avi'):
        # carpenter ant properties
        m = 0.028
        l = 1.5
        # com_fraction = 0.503
        # com_fraction = 0.6
        # value from binary mask method
        com_fraction = 0.72
    elif video_path.endswith('crazyant.mp4'):
        # crazy yellow ant properties
        m = 0.001
        l = 0.5
        com_fraction = 0.58
    elif video_path.endswith('26517_1_28.mp4') or video_path.endswith('locust.mp4'):
        # locust properties
        m = 1.5
        l = 4.5
        com_fraction = 0.445
    elif video_path.endswith('firebug_cropped.avi'):
        # firebug properties
        m = 0.045
        l = 0.9
        # com_fraction = 0.5
        # value from binary mask method
        com_fraction = 0.563
    else:
        m = 1
        l = 3.6
        com_fraction = 0.41
        # raise ValueError("Unknown video file. Please specify the mass and length of the insect.")

    i_cm = dm.find_inertia(m,l, com_fraction) # moment of inertia in g*cm^2

    print(f"Center of Mass Fraction: {com_fraction}")

    average_kappas = []
    print(f"Moment of Inertia about CoM: {i_cm}")

    normalized_locations = analyzer.get_normalized_locations(com_fraction)

    deltas = {string: [] for string in analyzer.bodyparts}
    # window_size = 10 # window size in frames
    for bodypart in analyzer.bodyparts:
        plt.title(f'{bodypart} delta')
        plt.plot([normalized_locations[bodypart][i][0] for i in range(len(normalized_locations[bodypart]))])
        plt.plot([normalized_locations[bodypart][i][1] for i in range(len(normalized_locations[bodypart]))])
        plt.legend(['dx', 'dy'])
        plt.xlabel("Time")
        plt.ylabel("Delta")
        plt.plot(deltas[bodypart])
        plt.savefig(f"../DLC/plotting/deltas/{bodypart}_delta.png")
        plt.clf()

    # none to 0 for kappa calculations
    deltas = {string: [] for string in analyzer.bodyparts}
    kappas = {string: [] for string in analyzer.bodyparts}

    rotated_normalized_locations = {string: [] for string in analyzer.bodyparts}
    for i in range(len(normalized_locations["head"])):
        for bodypart in analyzer.bodyparts:
            vector = normalized_locations[bodypart][i]
            if vector == (None, None):
                rotated_normalized_locations[bodypart].append((np.nan, np.nan)) # np.nan instead of None
                deltas[bodypart].append(np.nan)   # changes here
                # deltas[bodypart].append(0)
            else:
                rot_vector = mh.rotate_to_align_with_y_axis(vector, normalized_locations["tail"][i])
                rotated_normalized_locations[bodypart].append(rot_vector)
                deltas[bodypart].append(rot_vector[1])

    first_valid_idx = None
    for i, (tail_pos, head_pos) in enumerate(zip(rotated_normalized_locations["tail"], rotated_normalized_locations["head"])):
        tail_y = tail_pos[1]
        head_y = head_pos[1]
        if not np.isnan(tail_y) and not np.isnan(head_y) and tail_y != head_y:
            first_valid_idx = i
            break

    if first_valid_idx is None:
        raise ValueError("Could not compute conversion rate: no valid head/tail frame found.")

    conversion_rate = l / (
        rotated_normalized_locations["tail"][first_valid_idx][1]
        - rotated_normalized_locations["head"][first_valid_idx][1]
    )  # cm per pixel

    for bodypart in analyzer.bodyparts:
        # plot trajectory of bodyparts
        plt.title(f'{bodypart} delta')
        plt.plot([rotated_normalized_locations[bodypart][i][0] for i in range(len(rotated_normalized_locations[bodypart]))])
        plt.plot([rotated_normalized_locations[bodypart][i][1] for i in range(len(rotated_normalized_locations[bodypart]))])
        plt.legend(['dx', 'dy'])
        plt.xlabel("Time")
        plt.ylabel("Delta")
        plt.savefig(f"../DLC/plotting/rotated_deltas/{bodypart}_delta.png")
        plt.clf()

        # extract deltas and convert to cm
        deltas[bodypart] = np.array(deltas[bodypart]) * conversion_rate

        kappas[bodypart] = curvity(i_cm, m, deltas[bodypart])

        # plot kappas
        plt.title(f'{bodypart} bodypart contribution to curvity')
        plt.plot(kappas[bodypart])

        plt.legend(['kappa'])
        plt.xlabel("Time")
        plt.ylabel("Kappa")
        plt.savefig(f"../DLC/plotting/rotated_deltas/{bodypart}_kappa.png")
        plt.clf()


    # sum all kappas
    total_kappa = np.zeros(len(kappas["head"]))
    for bodypart in analyzer.bodyparts:
        if bodypart != "head" and bodypart != "tail":
            total_kappa += np.nan_to_num(kappas[bodypart])

    # divide total_kappa elementwise by the number of bodyparts that arent np.nan
    for i in range(len(total_kappa)):
        counter = 0
        for bodypart in analyzer.bodyparts:
            if bodypart != "head" and bodypart != "tail" and np.isnan(kappas[bodypart][i]):
                counter += 1
        total_kappa[i] = total_kappa[i] / (len(analyzer.bodyparts) - 2 - counter)

    # add moving average of total_kappa
    window_size = int(analyzer.fps) # window size in frames
    moving_avg_total_kappa = np.convolve(total_kappa, np.ones(window_size) / window_size, mode='same')

    # name of insect. The name should start from the last / in the video path and end before the .mp4
    name = video_path.split('/')[-1]
    name = name.split('.')[0]

    # plot x-axis in seconds
    time_in_seconds = np.arange(len(total_kappa)) / analyzer.fps

    # custom section of plot
    # values for locust 28:
    if video_path.endswith('26517_1_28.mp4'):
        window_start = 600
        window_end = 950
        name = 'Locust'
    # values for crazyant:
    elif video_path.endswith('crazyant.mp4'):
        window_start = 0
        window_end = int(analyzer.frame_count * 0.55)
        name = 'Yellow Crazy Ant'
    # values for carpenter ant:
    elif video_path.endswith('26517_1_89_cropped.avi'):
        window_start = 0
        window_end = analyzer.frame_count
        name = 'Carpenter Ant'
    # values for firebug:
    elif video_path.endswith('firebug_cropped.avi'):
        window_start = 0
        window_end = analyzer.frame_count
        name = 'Firebug'
    elif video_path.endswith('3Dec10shuffle2_snapshot_120_p60_labeled.mp4'):
        window_start = 0
        window_end = 90
    else:
        window_start = 0
        window_end = analyzer.frame_count

    plt.title(f'Curvity {name}')
    plt.plot(time_in_seconds[window_start:window_end], [0 for _ in range(len(total_kappa[window_start:window_end]))], color='black')
    plt.plot(time_in_seconds[window_start:window_end], total_kappa[window_start:window_end])
    plt.plot(time_in_seconds[window_start:window_end], moving_avg_total_kappa[window_start:window_end])

    relevant_kappas = total_kappa[window_start:window_end]
    grand_average_kappa = np.average(relevant_kappas[~np.isnan(relevant_kappas)])

    average_kappas.append(grand_average_kappa)
    print(f"Mean curvity: {grand_average_kappa}")

    # find the standard error of the mean
    sem = np.std(relevant_kappas[~np.isnan(relevant_kappas)]) / np.sqrt(len(relevant_kappas[~np.isnan(relevant_kappas)]))
    print(f"Standard error of the mean: {sem}")

    # ax = plt.gca()
    # ax.set_ylim([-1.3, 1.9])
    plt.legend(['_','Curvity', 'Moving average'])
    plt.xlabel("Time (s)")
    plt.ylabel("Curvity (cm$^{-1}$)")
    plt.savefig(f"../DLC/plotting/rotated_deltas/total_kappa_{name}.png")
    plt.clf()

    cap = cv2.VideoCapture(video_path)

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Define the codec and create VideoWriter object to save rotated video
    output_size = 400  # Square size = output_size x output_size
    half_size = output_size // 2
    out = cv2.VideoWriter('../DLC/plotting/rotated_deltas/video.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (output_size, output_size))

    # Rotation angle
    coms = analyzer.find_coms(com_fraction)

    rotation_angle = 0

    for i in range(analyzer.frame_count):
        ret, frame = cap.read()
        if not ret:
            break

        if normalized_locations['head'][i] != (None, None):
            rotation_angle = mh.get_rot_angle_y_axis(normalized_locations['tail'][i])  # Change to desired angle
            rotation_angle = np.rad2deg(rotation_angle)
            painter = Painter(frame)
            # painter.paint_line(coms[i], analyzer.locations['head'][i])
            # painter.paint_line(analyzer.locations['head'][i], analyzer.locations['tail'][i])
            # draw a line perpendicular to the head-tail line at the midpoint

            # midline = mh.find_perpendicular_bisector(frame_height, (analyzer.locations['head'][i][0], analyzer.locations['head'][i][1], analyzer.locations['tail'][i][0], analyzer.locations['tail'][i][1]))
            # painter.paint_com(coms[i])
            # for bodypart in analyzer.bodyparts:
            #     if normalized_locations[bodypart][i] != (None, None):
            #         painter.paint_circle(analyzer.locations[bodypart][i], 5)

        # Get the center of the frame
        center = coms[i]

        # Compute the rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1)

        # Get the rotated frame
        rotated_frame = cv2.warpAffine(frame, rotation_matrix, (frame_width, frame_height))

        # Define the square region of interest (ROI) centered at the COM
        center_x, center_y = int(coms[i][0]), int(coms[i][1])

        # Calculate the top-left and bottom-right corners of the square
        top_left_x = center_x - half_size
        top_left_y = center_y - half_size
        bottom_right_x = center_x + half_size
        bottom_right_y = center_y + half_size

        # Create a black canvas for the output square
        square_roi = np.zeros((output_size, output_size, 3), dtype=np.uint8)

        # Determine valid frame coordinates
        valid_top_left_x = max(top_left_x, 0)
        valid_top_left_y = max(top_left_y, 0)
        valid_bottom_right_x = min(bottom_right_x, frame_width)
        valid_bottom_right_y = min(bottom_right_y, frame_height)

        # Determine where to place the valid part on the black canvas
        canvas_top_left_x = max(0, -top_left_x)
        canvas_top_left_y = max(0, -top_left_y)

        # Extract the valid ROI from the frame
        valid_roi = rotated_frame[valid_top_left_y:valid_bottom_right_y, valid_top_left_x:valid_bottom_right_x]

        # Place the valid ROI onto the black canvas
        square_roi[
            canvas_top_left_y:canvas_top_left_y + valid_roi.shape[0],
            canvas_top_left_x:canvas_top_left_x + valid_roi.shape[1]
        ] = valid_roi

        # window_size = analyzer.frame_count
        # window_size = 1

        # paint the bodypart trail and the delta arrow
        painter = Painter(square_roi)
        for bodypart in analyzer.bodyparts:
            painter.paint_line((0,half_size),(output_size, half_size))
            if bodypart != "head" and bodypart != "tail":
                # for j in range(max(0, i - window_size), i):
                if normalized_locations[bodypart][i] != (None, None):
                    location = rotated_normalized_locations[bodypart][i].copy()
                    location[0] = location[0] + half_size
                    location[1] = location[1] + half_size
                    # painter.paint_circle(location, 1, color=(0, 0, int(255-(((i-j)/window_size)*255))))
                    start = (location[0], half_size)
                    end = location
                    if location[1] > half_size:
                        color = (0, 0, 255)
                    else:
                        color = (0, 255, 0)
                    painter.paint_arrow(start, end, color)

        # Write the padded square ROI to the output video
        out.write(square_roi)

        # Display the frame (optional)
        cv2.imshow('Rotated Frame', square_roi)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to quit
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    

if __name__ == "__main__":
    main()