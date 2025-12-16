
import numpy as np
import gymnasium as gym

from hallway_env import RobotHallwayEnv
from value_iteration_lib import ValueIteration
from policy_lib import PolicyExtractor
from visualization_lib import GymnasiumVisualizer

def run_episode(env, policy, start_state=0, max_steps=100):
    """Run one episode using the policy"""
    trajectory = []
    actions = []
    rewards = []
    
    state, _ = env.reset(options={'start_state': start_state})
    trajectory.append(state)
    total_reward = 0
    
    for step in range(max_steps):
        if state == env.terminal_state:
            break
        
        action = int(policy[state])
        actions.append(action)
        
        state, reward, terminated, truncated, info = env.step(action)
        
        trajectory.append(state)
        rewards.append(reward)
        total_reward += reward
        
        if terminated:
            break
    
    return trajectory, actions, rewards, total_reward

def main():
    """Main execution"""
    print("\n" + "="*70)
    print("  ROBOT HALLWAY MDP - GYMNASIUM IMPLEMENTATION")
    print("  Value Iteration with Animated Visualization")
    print("="*70)
    
    np.random.seed(42)
    
    print("\n[1/6] Creating Gymnasium Environment...")
    env = RobotHallwayEnv()
    env.print_info()
    
    print("\n[2/6] Running Value Iteration...")
    solver = ValueIteration(env, theta=1e-6)
    V_optimal = solver.solve(verbose=True)
    
    print("\n[3/6] Extracting Optimal Policy...")
    policy_extractor = PolicyExtractor(env, V_optimal)
    optimal_policy = policy_extractor.extract(verbose=True)
    
    print("\n[4/6] Running Simulations with Gymnasium...")
    print("="*60)
    print("SIMULATION RESULTS")
    print("="*60)
    
    all_results = []
    for start_state in [0, 1, 2]:
        print("\nStart State %d:" % start_state)
        for ep in range(3):
            traj, acts, rews, total_rew = run_episode(env, optimal_policy, start_state)
            all_results.append((traj, acts, rews))
            
            traj_str = ' -> '.join(map(str, traj))
            print("  Episode %d: %s (Steps=%d, Reward=%.2f)" % 
                  (ep + 1, traj_str, len(acts), total_rew))
    
    print("="*60)
    
    print("\n[5/6] Generating Visualizations...")
    visualizer = GymnasiumVisualizer(env)
    
    visualizer.plot_value_function(V_optimal, save=True)
    visualizer.plot_policy(optimal_policy, save=True)
    
    print("\n[6/6] Starting Animation...")
    print("Close the window to complete the program.")
    
    sample_traj, sample_acts, sample_rews = all_results[0]
    anim = visualizer.animate_episode(sample_traj, sample_acts, sample_rews)
    
    print("\n" + "="*70)
    print("  ✓ PROJECT COMPLETE!")
    print("  Files Generated:")
    print("    - value_function_gym.png")
    print("    - policy_gym.png")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()