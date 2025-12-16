import numpy as np

class PolicyExtractor:
    """Extract optimal policy from value function"""
    
    def __init__(self, env, value_function):
        self.env = env
        self.V = value_function
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.gamma = env.gamma
        
        self.policy = np.zeros(self.n_states, dtype=int)
        self.q_values = {}
    
    def compute_q_value(self, state, action):
        """Compute Q(s,a)"""
        q_value = 0.0
        
        for next_state, prob in self.env.get_all_transitions(state, action):
            old_state = self.env.current_state
            self.env.current_state = state
            reward = self.env._get_reward(state, next_state)
            self.env.current_state = old_state
            
            q_value += prob * (reward + self.gamma * self.V[next_state])
        
        return q_value
    
    def extract(self, verbose=True):
        """Extract optimal policy"""
        if verbose:
            print("\n" + "="*60)
            print("OPTIMAL POLICY EXTRACTION")
            print("="*60)
        
        for state in range(self.n_states):
            if state == self.env.terminal_state:
                self.policy[state] = -1  # No action needed
                if verbose:
                    print("State %d: TERMINAL" % state)
                continue
            
            q_vals = [self.compute_q_value(state, action) for action in range(self.n_actions)]
            self.q_values[state] = q_vals
            self.policy[state] = np.argmax(q_vals)
            
            if verbose:
                action_name = self.env.action_to_name[self.policy[state]]
                print("State %d: %s (Q_LEFT=%.3f, Q_RIGHT=%.3f)" % 
                      (state, action_name, q_vals[0], q_vals[1]))
        
        if verbose:
            print("="*60)
        
        return self.policy