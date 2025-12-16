import gymnasium as gym
from gymnasium import spaces
import numpy as np

class RobotHallwayEnv(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 1}
    
    def __init__(self, render_mode=None):
        super().__init__()
        
        self.n_states = 4
        self.n_actions = 2
        
        self.observation_space = spaces.Discrete(self.n_states)
        self.action_space = spaces.Discrete(self.n_actions)
        
        self.terminal_state = 3
        self.p_intended = 0.8
        self.p_stay = 0.2
        self.goal_reward = 10.0
        self.step_penalty = -1.0
        self.gamma = 0.9
        
        self.current_state = 0
        self.render_mode = render_mode
        
        self.action_to_name = {0: 'LEFT', 1: 'RIGHT'}
        self.name_to_action = {'LEFT': 0, 'RIGHT': 1}
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        if options and 'start_state' in options:
            self.current_state = options['start_state']
        else:
            self.current_state = 0
        
        return self.current_state, {}
    
    def step(self, action):
        if self.current_state == self.terminal_state:
            return self.current_state, 0.0, True, False, {}
        
        old_state = self.current_state
        
        if np.random.random() < self.p_intended:
            if action == 1:  # RIGHT
                self.current_state = min(self.current_state + 1, self.n_states - 1)
            elif action == 0:  # LEFT
                self.current_state = max(self.current_state - 1, 0)
        
        reward = self._get_reward(old_state, self.current_state)
        terminated = (self.current_state == self.terminal_state)
        
        info = {
            'old_state': old_state,
            'action_name': self.action_to_name[action]
        }
        
        return self.current_state, reward, terminated, False, info
    
    def _get_reward(self, old_state, new_state):
        """Calculate reward for transition"""
        if new_state == self.terminal_state and old_state != self.terminal_state:
            return self.goal_reward
        if old_state == self.terminal_state:
            return 0.0
        return self.step_penalty
    
    def get_transition_prob(self, state, action, next_state):
        """Get transition probability P(s'|s,a)"""
        if state == self.terminal_state:
            return 1.0 if next_state == state else 0.0
        
        intended_next = self._get_intended_next_state(state, action)
        stay_next = state
        
        prob = 0.0
        if next_state == intended_next:
            prob += self.p_intended
        if next_state == stay_next:
            prob += self.p_stay
        return prob
    
    def _get_intended_next_state(self, state, action):
        """Get intended next state (without stochasticity)"""
        if action == 1:  # RIGHT
            return min(state + 1, self.n_states - 1)
        elif action == 0:  # LEFT
            return max(state - 1, 0)
        return state
    
    def get_all_transitions(self, state, action):
        """Get all possible transitions from (state, action)"""
        if state == self.terminal_state:
            return [(state, 1.0)]
        
        transitions = {}
        intended_next = self._get_intended_next_state(state, action)
        transitions[intended_next] = transitions.get(intended_next, 0) + self.p_intended
        
        stay_next = state
        transitions[stay_next] = transitions.get(stay_next, 0) + self.p_stay
        
        return list(transitions.items())
    
    def render(self):
        """Render current state"""
        if self.render_mode == "human":
            hallway = ['.'] * self.n_states
            hallway[self.current_state] = 'R'
            print(' '.join(hallway))
    
    def print_info(self):
        print("="*60)
        print("GYMNASIUM ENVIRONMENT: RobotHallwayEnv")
        print("="*60)
        print("State Space:", self.observation_space)
        print("Action Space:", self.action_space)
        print("  Actions: 0=LEFT, 1=RIGHT")
        print("Terminal State:", self.terminal_state)
        print("Discount Factor (gamma):", self.gamma)
        print("Transition Probabilities:")
        print("  - Intended:", self.p_intended)
        print("  - Stay:", self.p_stay)
        print("Rewards:")
        print("  - Goal:", self.goal_reward)
        print("  - Step penalty:", self.step_penalty)
        print("="*60)