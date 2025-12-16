
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle
import numpy as np

class GymnasiumVisualizer:
    """Visualization tools for Gymnasium Environment"""
    
    def __init__(self, env):
        self.env = env
    
    def plot_value_function(self, V, save=True):
        """Plot value function"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        states = list(range(len(V)))
        colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
        
        bars = ax.bar(states, V, color=colors, edgecolor='black', linewidth=2, alpha=0.8)
        ax.set_xlabel('State', fontsize=14, fontweight='bold')
        ax.set_ylabel('Value V(s)', fontsize=14, fontweight='bold')
        ax.set_title('Optimal Value Function V*(s) - Gymnasium', fontsize=16, fontweight='bold')
        ax.set_xticks(states)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars, V):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   '%.3f' % value, ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        plt.tight_layout()
        if save:
            plt.savefig('value_function_gym.png', dpi=300, bbox_inches='tight')
            print("\n✓ Saved: value_function_gym.png")
        plt.show()
    
    def plot_policy(self, policy, save=True):
        """Plot optimal policy"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        states = list(range(len(policy)))
        colors = []
        labels = []
        
        for state in states:
            if state == self.env.terminal_state:
                colors.append('#e74c3c')
                labels.append('GOAL')
            elif policy[state] == 1:  # RIGHT
                colors.append('#2ecc71')
                labels.append('RIGHT')
            else:  # LEFT
                colors.append('#3498db')
                labels.append('LEFT')
        
        bars = ax.bar(states, [1]*len(states), color=colors, edgecolor='black', linewidth=2)
        ax.set_xlabel('State', fontsize=14, fontweight='bold')
        ax.set_ylabel('Action', fontsize=14, fontweight='bold')
        ax.set_title('Optimal Policy π*(s) - Gymnasium', fontsize=16, fontweight='bold')
        ax.set_xticks(states)
        ax.set_yticks([])
        
        for state, bar, label in zip(states, bars, labels):
            ax.text(bar.get_x() + bar.get_width()/2., 0.5,
                   label, ha='center', va='center', 
                   fontweight='bold', fontsize=13, color='white')
        
        plt.tight_layout()
        if save:
            plt.savefig('policy_gym.png', dpi=300, bbox_inches='tight')
            print("✓ Saved: policy_gym.png")
        plt.show()
    
    def animate_episode(self, trajectory, actions, rewards):
        """Animate robot movement through hallway"""
        print("\n" + "="*60)
        print("GYMNASIUM ANIMATED VISUALIZATION")
        print("="*60)
        print("Animating %d steps..." % len(trajectory))
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9))
        fig.suptitle('Robot Hallway - Gymnasium Environment', 
                    fontsize=16, fontweight='bold')
        
        def init():
            ax1.clear()
            ax2.clear()
            return []
        
        def update(frame):
            ax1.clear()
            ax2.clear()
            
            current_state = trajectory[frame]
            
            ax1.set_xlim(-0.5, 3.5)
            ax1.set_ylim(-2, 2.5)
            ax1.set_aspect('equal')
            ax1.axis('off')
            ax1.set_title('Step %d / %d' % (frame, len(trajectory)-1), 
                         fontsize=14, fontweight='bold')
            
            for i in range(self.env.n_states):
                if i == self.env.terminal_state:
                    color = '#FFD700'
                    ax1.add_patch(Rectangle((i-0.45, -0.45), 0.9, 0.9, 
                                           facecolor=color, edgecolor='darkgreen', linewidth=4))
                    ax1.text(i, -1.1, '★ GOAL ★', ha='center', fontsize=13, 
                            fontweight='bold', color='darkgreen')
                else:
                    color = '#E8E8E8'
                    ax1.add_patch(Rectangle((i-0.45, -0.45), 0.9, 0.9, 
                                           facecolor=color, edgecolor='black', linewidth=2))
                
                ax1.text(i, 0.8, 'S%d' % i, ha='center', fontsize=12, fontweight='bold')
            
            robot_circle = Circle((current_state, 0), 0.35, color='#FF4444', 
                                 zorder=10, edgecolor='darkred', linewidth=3)
            ax1.add_patch(robot_circle)
            ax1.text(current_state, 0, '🤖', ha='center', va='center', 
                    fontsize=25, zorder=11)
            
            if frame < len(actions):
                action = actions[frame]
                action_name = self.env.action_to_name[action]
                
                arrow_props = dict(arrowstyle='->', lw=4, color='blue')
                if action == 1:  # RIGHT
                    ax1.annotate('', xy=(current_state + 0.6, 0.6), 
                               xytext=(current_state + 0.1, 0.6), arrowprops=arrow_props)
                else:  # LEFT
                    ax1.annotate('', xy=(current_state - 0.6, 0.6), 
                               xytext=(current_state - 0.1, 0.6), arrowprops=arrow_props)
                
                ax1.text(1.5, 1.8, 'Action: %s' % action_name, ha='center', 
                        fontsize=14, fontweight='bold', 
                        bbox=dict(boxstyle='round,pad=0.7', facecolor='lightblue', 
                                 edgecolor='blue', linewidth=2))
            
            cumulative_reward = sum(rewards[:frame]) if frame > 0 else 0
            info_text = 'State: %d\nStep: %d\nReward: %.1f' % (
                current_state, frame, cumulative_reward)
            ax1.text(1.5, -1.7, info_text, ha='center', fontsize=12,
                    bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow', 
                             edgecolor='orange', linewidth=2))
            
            ax2.clear()
            steps = list(range(frame + 1))
            states = trajectory[:frame + 1]
            ax2.plot(steps, states, 'o-', linewidth=3, markersize=10, 
                    color='darkblue', markerfacecolor='lightblue', 
                    markeredgewidth=2, markeredgecolor='darkblue')
            ax2.set_xlabel('Step', fontsize=13, fontweight='bold')
            ax2.set_ylabel('State', fontsize=13, fontweight='bold')
            ax2.set_title('Trajectory', fontsize=14, fontweight='bold')
            ax2.set_ylim(-0.5, 3.5)
            ax2.set_yticks(list(range(self.env.n_states)))
            ax2.grid(True, alpha=0.4, linestyle='--')
            ax2.axhline(y=self.env.terminal_state, color='gold', 
                       linestyle='--', linewidth=3, label='Goal', alpha=0.7)
            ax2.legend(loc='upper left', fontsize=11)
            ax2.set_facecolor('#f5f5f5')
            
            return []
        
        anim = animation.FuncAnimation(
            fig, update, init_func=init, frames=len(trajectory),
            interval=1000, repeat=True, blit=False
        )
        
        plt.tight_layout()
        plt.show()
        
        return anim