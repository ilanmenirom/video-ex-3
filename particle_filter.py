import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# change IDs to your IDs.
ID1 = "206784514"
ID2 = "204326250"

ID = "HW3_{0}_{1}".format(ID1, ID2)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS, exist_ok=True)
IMAGE_DIR_PATH = os.path.join(BASE_DIR, "Images")

# SET NUMBER OF PARTICLES
N = 100

# Initial Settings
s_initial = [297,    # x center
             139,    # y center
              16,    # half width
              43,    # half height
               0,    # velocity x
               0]    # velocity y


def predict_particles(s_prior: np.ndarray) -> np.ndarray:
    """Progress the prior state with time and add noise.

    Note that we explicitly did not tell you how to add the noise.
    We allow additional manipulations to the state if you think these are necessary.

    Keep the state as float: do NOT round/cast it to int here, otherwise small
    noise values (e.g. on the velocity) are truncated to zero.
    compute_normalized_histogram rounds the state when it crops the image.

    Args:
        s_prior: np.ndarray. The prior state.
    Return:
        state_drifted: np.ndarray. The prior state after drift (applying the motion model) and adding the noise.
    """
    s_prior = s_prior.astype(float)
    state_drifted = s_prior.copy()
    x_v, y_v = state_drifted[4], state_drifted[5]  # given the form definition on assignment Part A
    state_drifted[0] += x_v
    state_drifted[1] += y_v
    noise_sigma = 0.1  # arbitrary noise
    state_drifted += np.random.normal(0, noise_sigma, size=state_drifted.shape)
    return state_drifted


def compute_normalized_histogram(image: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Compute the normalized histogram using the state parameters.

    The rectangle is centered at (xc, yc) and spans the FULL width and height:
    x in [xc - half_width, xc + half_width], y in [yc - half_height, yc + half_height].
    Clip the rectangle to the image boundaries (particles may drift outside the image).
    Note: the image is indexed as image[y, x] and cv2.imread returns BGR.

    Args:
        image: np.ndarray. The image we want to crop the rectangle from.
        state: np.ndarray. State candidate.

    Return:
        hist: np.ndarray. histogram of quantized colors.
    """
    state = np.floor(state)
    state = state.astype(int)
    hist = np.zeros((16, 16, 16))
    """ DELETE THE LINE ABOVE AND:
        INSERT YOUR CODE HERE."""
    hist = np.reshape(hist, 16 * 16 * 16)

    # normalize
    hist = hist / np.sum(hist)

    return hist


def sample_particles(previous_state: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """Sample particles from the previous state according to the cdf.

    If additional processing to the returned state is needed - feel free to do it.
    Note: due to floating point errors cdf[-1] may be slightly smaller than 1,
    make sure every random r in [0, 1] is mapped to a valid particle index.

    Args:
        previous_state: np.ndarray. previous state, shape: (6, N)
        cdf: np.ndarray. cummulative distribution function: (N, )

    Return:
        s_next: np.ndarray. Sampled particles. shape: (6, N)
    """
    r = np.random.uniform(0, 1, cdf.shape)  # random uniform
    cdf_fixed = cdf.copy()
    cdf_fixed[-1] = 1.0  # fix final cumulative probability
    j = np.searchsorted(cdf_fixed, r)  # smallest index above r
    S_next = previous_state[:, j]
    return S_next


def bhattacharyya_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Calculate the Bhattacharyya-based similarity between two histograms p and q.

    Despite the function name, this is a SIMILARITY score (higher = more similar),
    used directly as the particle weight:
        w = exp(20 * sum_i sqrt(p_i * q_i))

    Args:
        p: np.ndarray. first histogram.
        q: np.ndarray. second histogram.

    Return:
        distance: float. The Bhattacharyya-based similarity.
    """
    distance = 0
    """ DELETE THE LINE ABOVE AND:
        INSERT YOUR CODE HERE."""
    return distance


def show_particles(image: np.ndarray, state: np.ndarray, W: np.ndarray, frame_index: int, ID: str,
                  frame_index_to_mean_state: dict, frame_index_to_max_state: dict,
                  ) -> tuple:
    """Plot the average particle (green) and the max-weight particle (red).

    patches.Rectangle expects the TOP-LEFT corner (x, y) and the FULL width and height,
    so convert from the state (center + half sizes) accordingly.
    """
    fig, ax = plt.subplots(1)
    image = image[:,:,::-1]
    plt.imshow(image)
    plt.title(ID + " - Frame number = " + str(frame_index))

    # Avg particle box
    x_center, y_center, w_half, h_half, _, _ = state
    x, y = x_center - w_half, y_center - h_half
    w, h = w_half * 2, h_half * 2  # note: small w = width, big W = weight (input)
    x_avg, y_avg, w_avg, h_avg = x.mean(), y.mean(), w.mean(), h.mean()


    rect = patches.Rectangle((x_avg, y_avg), w_avg, h_avg, linewidth=1, edgecolor='g', facecolor='none')
    ax.add_patch(rect)

    # calculate Max particle box
    max_idx = np.argmax(W)
    x_max, y_max, w_max, h_max = x[max_idx], y[max_idx], w[max_idx], h[max_idx]

    rect = patches.Rectangle((x_max, y_max), w_max, h_max, linewidth=1, edgecolor='r', facecolor='none')
    ax.add_patch(rect)
    plt.show(block=False)

    fig.savefig(os.path.join(RESULTS, ID + "-" + str(frame_index) + ".png"))
    plt.close(fig)
    frame_index_to_mean_state[frame_index] = [float(x) for x in [x_avg, y_avg, w_avg, h_avg]]
    frame_index_to_max_state[frame_index] = [float(x) for x in [x_max, y_max, w_max, h_max]]
    return frame_index_to_mean_state, frame_index_to_max_state


def main():
    state_at_first_frame = np.tile(np.array(s_initial, dtype=float)[:, None], (1, N))
    S = predict_particles(state_at_first_frame)

    # LOAD FIRST IMAGE
    image = cv2.imread(os.path.join(IMAGE_DIR_PATH, "001.png"))

    # COMPUTE NORMALIZED HISTOGRAM
    q = compute_normalized_histogram(image, s_initial)

    # COMPUTE NORMALIZED WEIGHTS (W) AND PREDICTOR CDFS (C)
    # YOU NEED TO FILL THIS PART WITH CODE:
    """INSERT YOUR CODE HERE."""

    images_processed = 1

    # MAIN TRACKING LOOP
    image_name_list = [name for name in os.listdir(IMAGE_DIR_PATH) if name.endswith(".png")]
    image_name_list.sort()
    frame_index_to_avg_state = {}
    frame_index_to_max_state = {}
    for image_name in image_name_list[1:]:

        S_prev = S

        # LOAD NEW IMAGE FRAME
        image_path = os.path.join(IMAGE_DIR_PATH, image_name)
        current_image = cv2.imread(image_path)

        # SAMPLE THE CURRENT PARTICLE FILTERS
        S_next_tag = sample_particles(S_prev, C)

        # PREDICT THE NEXT PARTICLE FILTERS (YOU MAY ADD NOISE)
        S = predict_particles(S_next_tag)

        # COMPUTE NORMALIZED WEIGHTS (W) AND PREDICTOR CDFS (C)
        # YOU NEED TO FILL THIS PART WITH CODE:
        """INSERT YOUR CODE HERE."""

        # CREATE DETECTOR PLOTS
        images_processed += 1
        if 0 == images_processed%10:
            frame_index_to_avg_state, frame_index_to_max_state = show_particles(
                current_image, S, W, images_processed, ID, frame_index_to_avg_state, frame_index_to_max_state)

    with open(os.path.join(RESULTS, 'frame_index_to_avg_state.json'), 'w') as f:
        json.dump(frame_index_to_avg_state, f, indent=4)
    with open(os.path.join(RESULTS, 'frame_index_to_max_state.json'), 'w') as f:
        json.dump(frame_index_to_max_state, f, indent=4)


if __name__ == "__main__":
    main()
