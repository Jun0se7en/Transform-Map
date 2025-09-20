import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image   
import math

def kinematic_step(x, y, v, delta, psi, dt, wheelbase, length_rear):
    """
    Mô phỏng 1 bước chuyển động xe theo mô hình bicycle mở rộng (rear-axle offset).
    
    Args:
        x, y (float): Tọa độ hiện tại
        v (float): Vận tốc xe (m/s)
        delta (float): Góc lái (radian)
        psi (float): Hướng đầu xe (radian)
        dt (float): Bước thời gian (s)
        wheelbase (float): Khoảng cách giữa 2 trục bánh (L)
        length_rear (float): Khoảng cách từ bánh sau đến trọng tâm xe (Lr)

    Returns:
        Tuple[float, float, float]: Vị trí và heading mới (x', y', psi')
    """
    MAX_STEER = math.radians(25)
    
    # new_velocity = velocity + self.delta_time * acceleration
    new_velocity = v
    # new_steer = MAX_STEER if delta > MAX_STEER else -MAX_STEER if delta < -MAX_STEER else delta
    new_steer = delta
    angular_velocity = new_velocity * np.tan(new_steer) / wheelbase
    # angular_velocity = math.radians(25) * 10
    new_yaw = psi + angular_velocity * dt
    
    new_yaw = (new_yaw + np.pi) % (2 * np.pi) - np.pi
    
    velocity_delta = new_velocity * dt
    cos_new_yaw = np.cos(new_yaw)
    sin_new_yaw = np.sin(new_yaw)

    x = x + velocity_delta * cos_new_yaw
    y = y + velocity_delta * sin_new_yaw
    psi = np.arctan2(sin_new_yaw, cos_new_yaw)

    return x, y, psi, new_velocity

def find_closest_and_next_points(current_position, reference_path, horizon = 3):
    """
    Find the closest reference point and the next target for MPC.
    
    Args:
        current_position (tuple): The current (x, y) position.
        reference_path (list): A list of reference points [(x1, y1), (x2, y2), ...].
        
    Returns:
        tuple: The closest point and the next target point.
    """
    distances = [np.linalg.norm(np.array(current_position) - np.array(point)) for point in reference_path]
    closest_index = np.argmin(distances)
    closest_point = reference_path[closest_index]
    if closest_index + 1 > len(reference_path):
        return None
    if closest_index + horizon > len(reference_path):
        return closest_point, reference_path[closest_index + 1:]
    else:
        return closest_point, reference_path[closest_index + 1: closest_index+horizon+1]

def find_angle(current_position, target_positions):
    """
    Calculate the angle (in radians) at current_position formed by the two vectors:
    current_position -> target_positions[0] and current_position -> target_positions[1]
    
    Args:
        current_position (tuple): The current (x, y) position.
        target_positions (tuple): Two target positions ((x1, y1), (x2, y2)).
        
    Returns:
        float: The angle in radians.
    """
    assert len(target_positions) == 2, "target_positions must contain exactly two points."
    
    ax, ay = current_position
    bx, by = target_positions[0]
    cx, cy = target_positions[1]
    
    # Vector BA and BC
    ba = np.array([ax - bx, ay - by])
    bc = np.array([cx - bx, cy - by])
    
    # Compute the cosine of the angle
    dot_product = np.dot(ba, bc)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    # Avoid division by zero
    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    # Clamp the cosine value to [-1, 1] to avoid NaN from arccos due to floating point error
    cos_angle = np.clip(dot_product / (norm_ba * norm_bc), -1.0, 1.0)
    
    angle_rad = np.arccos(cos_angle)
    return math.degrees(angle_rad)
    
def head_to_target(current_position, target_position):
    """
    Calculate the heading angle in degrees from current_position to target_position.
    
    Args:
        current_position (tuple): The current (x, y) position.
        target_position (tuple): The target (x, y) position.
        
    Returns:
        float: The heading angle in degrees.
    """
    dx = target_position[0] - current_position[0]
    dy = target_position[1] - current_position[1]
    angle_rad = math.atan2(dy, dx)
    return math.degrees(angle_rad)

def find_steering_angle(current_position, closest_point, next_target_point, current_heading):
    """
    Calculate the steering angle based on the current position, closest point, next target point, and current heading.
    
    Args:
        current_position (tuple): The current (x, y) position.
        closest_point (tuple): The closest reference point (x, y).
        next_target_point (tuple): The next target point (x, y).
        current_heading (float): The current heading in degrees.
        
    Returns:
        float: The calculated steering angle in degrees.
    """
    ac = np.array([next_target_point[0] - current_position[0], next_target_point[1] - current_position[1]])
    xac = np.arccos(ac[0] / np.linalg.norm(ac)) if np.linalg.norm(ac) != 0 else 0
    beta_xac = xac - np.radians(current_heading)
    
    ab = np.array([closest_point[0] - current_position[0], closest_point[1] - current_position[1]])
    xab = np.arccos(ab[0] / np.linalg.norm(ab)) if np.linalg.norm(ab) != 0 else 0
    alpha_xab = xab - np.radians(current_heading)
    
    bc = np.array([next_target_point[0] - closest_point[0], next_target_point[1] - closest_point[1]])
    print(f'bc: {np.linalg.norm(bc)}')
    print(f'ab: {np.linalg.norm(ab)}')
    
    steering = alpha_xab + (beta_xac - alpha_xab) * np.abs(((np.linalg.norm(bc) - np.linalg.norm(ab)) / (np.linalg.norm(bc) - 10)))
    
    return math.degrees(steering), math.degrees(alpha_xab), math.degrees(beta_xac)

if __name__ == "__main__":
    
    # Example usage
    # -------- 1. Đọc & resize --------------------------------------------------
    img_path  = "./BFMC2025_Map.png"           # tệp gốc
    img       = Image.open(img_path)

    # Nếu muốn giữ nguyên tỉ lệ nhưng chèn viền (letter-box) thì   img.thumbnail((400, 400))
    # Dưới đây là resize ép đúng 400×400:
    # img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img_resized = img.resize((400, 400), Image.LANCZOS)   # hoặc Image.BILINEAR

    # -------- 2. Tạo figure 400×400 px ----------------------------------------
    dpi = 100                                             # 100 px / inch
    fig = plt.figure(figsize=(4, 4), dpi=dpi)
    ax  = fig.add_subplot(111)
    
    
    
    df = pd.read_csv('./route_points.csv')
    ref_path = list(zip(df['x'].values, df['y'].values))
    
    # Current state 
    current_x = 40 # 40
    current_y = 30 # 30
    current_heading = 0
    velocity = 0.3  # Vận tốc ban đầu (m/s)
    
    trajectory = []
    wheelbase = 0.195  # Khoảng cách giữa 2 trục bánh xe (m)
    length_rear = 0.257  # Khoảng cách từ bánh sau đến trọng tâm xe (m)
    
    for i in range(100):
        # Find the closest point and the next target points
        try:
            closest_point, next_target_points = find_closest_and_next_points((current_x, current_y), ref_path, horizon=3)
            print(f"Closest Point: {closest_point}")
            print(f"Next Target Points: {next_target_points}")
            print( f"Angle at Current Position: {find_angle((current_x, current_y), [closest_point, next_target_points[0]])} degrees")
            angle = find_angle((current_x, current_y), [closest_point, next_target_points[0]])
            if angle < 90:
                # ax.scatter(closest_point[0], closest_point[1], color='red', s=50)
                ref_path.remove(closest_point)
                closest_point, next_target_points = find_closest_and_next_points((current_x, current_y), ref_path, horizon=3)
                print(f"Updated Closest Point: {closest_point}")
                # ax.scatter(closest_point[0], closest_point[1], color='yellow', s=50)
                print(f"Updated Next Target Points: {next_target_points}")
                print( f"Angle at Current Position: {find_angle((current_x, current_y), [closest_point, next_target_points[0]])} degrees")
            # else:
                # ax.scatter(closest_point[0], closest_point[1], color='yellow', s=50)
            
            ab = np.array([closest_point[0] - current_x, closest_point[1] - current_y])
            
            if np.linalg.norm(ab) < 10:
                ref_path.remove(closest_point)
                closest_point, next_target_points = find_closest_and_next_points((current_x, current_y), ref_path, horizon=3)
                print(f"Updated Closest Point: {closest_point}")
                print(f"Updated Next Target Points: {next_target_points}")
                print( f"Angle at Current Position: {find_angle((current_x, current_y), [closest_point, next_target_points[0]])} degrees")
            
            ### Calculate Steering Angle
            print(f"Current Position: ({current_x}, {current_y})")
            print(f"Steering Angle: {find_steering_angle((current_x, current_y), closest_point, next_target_points[0], current_heading)} degrees")
            print(f"Current Heading: {math.degrees(current_heading)} degrees")
            trajectory.append((current_x, current_y))
            # Update current position using kinematic model
            current_x, current_y, current_heading, velocity = kinematic_step(
                current_x, current_y, velocity, np.radians(find_steering_angle((current_x, current_y), closest_point, next_target_points[0], current_heading)[0]), 
                np.radians(current_heading), 0.1, wheelbase, length_rear
            )
        except:
            break
        #     print("No more points to process or an error occurred.")
    
    # -------- 3. Vẽ đường đi --------------------------------------------------
    trajectory = np.array(trajectory)
    ax.scatter(trajectory[:, 0], trajectory[:, 1], color='yellow', label='Trajectory')
    
    x, y = zip(*ref_path)  # unpack x and y coordinates for plotting

    # -------- 3. Hiển thị ảnh --------------------------------------------------
    ax.imshow(img_resized, origin='lower')
    ax.axis('off')                                        # ẩn khung & ticks
    ax.scatter(x, y)
    # Current position
    ax.scatter(current_x, current_y, color='green', s=100, label='Current Position')
    
    plt.tight_layout(pad=0)                               # bỏ viền trắng
    plt.show()