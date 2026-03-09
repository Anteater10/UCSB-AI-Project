# agent_A.py

from collections import deque
import heapq

if not hasattr(__import__(__name__), "state"):
    state = 'collecting_coins'

def reconstruct_path(came_from, current):
    total_path = deque([current])
    while current in came_from:
        current = came_from[current]
        total_path.appendleft(current)
    return list(total_path)

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def get_neighbors(position, cur_map, cur_car_positions):
    x, y = position
    neighbors = []
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        if 0 <= nx < len(cur_map) and 0 <= ny < len(cur_map[0]):
            cell = cur_map[nx][ny]
            if cell != 'wall' and (nx, ny) not in cur_car_positions:
                neighbors.append((nx, ny))
    return neighbors

def A_Star(start, goal, cur_map, cur_car_positions):
    open_set = []
    heapq.heappush(open_set, (0, start))
    
    came_from = {}
    
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    
    open_set_hash = {start}
    
    while open_set:
        current = heapq.heappop(open_set)[1]
        open_set_hash.remove(current)
        
        if current == goal:
            return reconstruct_path(came_from, current)
        
        for neighbor in get_neighbors(current, cur_map, cur_car_positions):
            tentative_g_score = g_score[current] + 1
            if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                if neighbor not in open_set_hash:
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
                    open_set_hash.add(neighbor)
    
    return None

def find_goal(cur_map):
    for x in range(len(cur_map)):
        for y in range(len(cur_map[0])):
            if cur_map[x][y] == 'goal':
                return (x, y)
    return None

def get_coins_within_area(cur_position, cur_coins, area_size=5):
    x, y = cur_position
    nearby_coins = []
    half_size = area_size // 2
    for coin in cur_coins:
        if abs(coin[0] - x) <= half_size and abs(coin[1] - y) <= half_size:
            nearby_coins.append(coin)
    return nearby_coins

def determine_move(current, next_step):
    cx, cy = current
    nx, ny = next_step
    if nx == cx and ny == cy - 1:
        return 'W'
    elif nx == cx and ny == cy + 1:
        return 'S'
    elif nx == cx - 1 and ny == cy:
        return 'A'
    elif nx == cx + 1 and ny == cy:
        return 'D'
    else:
        return 'I'

def logic_A(cur_map, cur_position, cur_coins, cur_car_positions, penalty_k):
    global state
    
    goal = find_goal(cur_map)
    
    if not goal:
        return 'I'
    
    nearby_coins = get_coins_within_area(cur_position, cur_coins, area_size=5)
    
    if nearby_coins:
        state = 'collecting_coins'
    else:
        state = 'going_to_goal'
    
    best_move = 'I'
    
    if state == 'collecting_coins' and nearby_coins:
        nearest_coin = min(nearby_coins, key=lambda coin: heuristic(cur_position, coin))
        path_to_coin = A_Star(cur_position, nearest_coin, cur_map, cur_car_positions)
        
        if path_to_coin and len(path_to_coin) >= 2:
            next_step = path_to_coin[1]
            best_move = determine_move(cur_position, next_step)
        else:
            state = 'going_to_goal'
    
    if state == 'going_to_goal':
        path_to_goal = A_Star(cur_position, goal, cur_map, cur_car_positions)
        
        if path_to_goal and len(path_to_goal) >= 2:
            next_step = path_to_goal[1]
            best_move = determine_move(cur_position, next_step)
        else:
            best_move = 'I'
    
    return best_move
