import pandas as pd
import numpy as np
import sys

def convert_wl_to_numeric(record):
    wins = sum(1 for char in record if char == 'W')
    if 'W' in record:
        longest_streak = max(len(streak) for streak in record.split('L') if 'W' in streak)
    else:
        longest_streak = 0
    return wins, longest_streak

def calculate_numerical_statistics(X, y):
    statistics = {}
    numeric_columns = X.select_dtypes(include=[np.number]).columns
    epsilon = 1e-6
    for column in numeric_columns:
        statistics[column] = {
            'mean_win': X[column][y == 1].mean(),
            'var_win': X[column][y == 1].var() + epsilon,
            'mean_loss': X[column][y == 0].mean(),
            'var_loss': X[column][y == 0].var() + epsilon
        }
    return statistics

def calculate_categorical_probabilities(X, y):
    categorical_columns = ['team_abbreviation_home', 'team_abbreviation_away', 'season_type']
    categorical_probabilities = {}
    for column in categorical_columns:
        probabilities = {}
        values = X[column].unique()
        class_counts = {
            'win': (y == 1).sum(),
            'loss': (y == 0).sum()
        }
        total_values = len(values)
        for value in values:
            count_win = ((X[column] == value) & (y == 1)).sum()
            count_loss = ((X[column] == value) & (y == 0)).sum()
            prob_win = (count_win + 1) / (class_counts['win'] + total_values)
            prob_loss = (count_loss + 1) / (class_counts['loss'] + total_values)
            probabilities[value] = {
                'win': prob_win,
                'loss': prob_loss
            }
        probabilities['__UNKNOWN__'] = {
            'win': 1 / (class_counts['win'] + total_values),
            'loss': 1 / (class_counts['loss'] + total_values)
        }
        categorical_probabilities[column] = probabilities
    return categorical_probabilities

def calculate_priors(y):
    priors = {
        'win': np.mean(y),
        'loss': 1 - np.mean(y)
    }
    return priors

def predict(X, numerical_stats, categorical_probs, priors, numerical_columns, categorical_columns):
    predictions = []
    for _, row in X.iterrows():
        log_prob_win = np.log(priors['win'])
        log_prob_loss = np.log(priors['loss'])

        for column in numerical_columns:
            mean_win = numerical_stats[column]['mean_win']
            var_win = numerical_stats[column]['var_win']
            mean_loss = numerical_stats[column]['mean_loss']
            var_loss = numerical_stats[column]['var_loss']

            x = row[column]
            exponent_win = - ((x - mean_win) ** 2) / (2 * var_win)
            log_likelihood_win = exponent_win - 0.5 * np.log(2 * np.pi * var_win)
            log_prob_win += log_likelihood_win

            exponent_loss = - ((x - mean_loss) ** 2) / (2 * var_loss)
            log_likelihood_loss = exponent_loss - 0.5 * np.log(2 * np.pi * var_loss)
            log_prob_loss += log_likelihood_loss

        for column in categorical_columns:
            value = row[column]
            if value in categorical_probs[column]:
                prob_win = categorical_probs[column][value]['win']
                prob_loss = categorical_probs[column][value]['loss']
            else:
                prob_win = categorical_probs[column]['__UNKNOWN__']['win']
                prob_loss = categorical_probs[column]['__UNKNOWN__']['loss']
            log_prob_win += np.log(prob_win)
            log_prob_loss += np.log(prob_loss)

        if log_prob_win > log_prob_loss:
            predictions.append(1)
        else:
            predictions.append(0)

    return predictions

def evaluate_predictions(y_true, y_pred):
    correct = sum(y_true == y_pred)
    accuracy = correct / len(y_true)
    return accuracy

def main():
    if len(sys.argv) != 3:
        print("Usage: python NaiveBayesClassifier.py <train_data.csv> <test_data.csv>")
        sys.exit(1)

    train_file = sys.argv[1]
    test_file = sys.argv[2]

    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)

    train_data[['home_wins', 'home_longest_streak']] = train_data['home_wl_pre5'].apply(
        lambda x: pd.Series(convert_wl_to_numeric(x)))
    train_data[['away_wins', 'away_longest_streak']] = train_data['away_wl_pre5'].apply(
        lambda x: pd.Series(convert_wl_to_numeric(x)))
    test_data[['home_wins', 'home_longest_streak']] = test_data['home_wl_pre5'].apply(
        lambda x: pd.Series(convert_wl_to_numeric(x)))
    test_data[['away_wins', 'away_longest_streak']] = test_data['away_wl_pre5'].apply(
        lambda x: pd.Series(convert_wl_to_numeric(x)))

    train_data = train_data.drop(['home_wl_pre5', 'away_wl_pre5'], axis=1)
    test_data = test_data.drop(['home_wl_pre5', 'away_wl_pre5'], axis=1)

    train_data['point_differential'] = train_data['pts_home_avg5'] - train_data['pts_away_avg5']
    test_data['point_differential'] = test_data['pts_home_avg5'] - test_data['pts_away_avg5']

    train_data['turnover_differential'] = train_data['tov_home_avg5'] - train_data['tov_away_avg5']
    test_data['turnover_differential'] = test_data['tov_home_avg5'] - test_data['tov_away_avg5']

    train_data['home_win_ratio'] = train_data['home_wins'] / 5
    train_data['away_win_ratio'] = train_data['away_wins'] / 5
    test_data['home_win_ratio'] = test_data['home_wins'] / 5
    test_data['away_win_ratio'] = test_data['away_wins'] / 5

    numerical_columns = [
        'point_differential', 'turnover_differential', 'home_win_ratio', 'away_win_ratio',
        'fg_pct_home_avg5', 'fg3_pct_home_avg5', 'reb_home_avg5', 'ast_home_avg5',
        'fg_pct_away_avg5', 'fg3_pct_away_avg5', 'reb_away_avg5', 'ast_away_avg5'
    ]
    categorical_columns = ['team_abbreviation_home', 'team_abbreviation_away', 'season_type']

    X_train = train_data[numerical_columns + categorical_columns]
    y_train = train_data['label']
    X_test = test_data[numerical_columns + categorical_columns]
    y_test = test_data['label'] if 'label' in test_data.columns else None

    numerical_stats = calculate_numerical_statistics(X_train[numerical_columns], y_train)
    categorical_probs = calculate_categorical_probabilities(X_train, y_train)
    priors = calculate_priors(y_train)

    y_pred = predict(X_test, numerical_stats, categorical_probs, priors, numerical_columns, categorical_columns)

    if y_test is not None:
        accuracy = evaluate_predictions(y_test, y_pred)
        print(f"Model accuracy: {accuracy * 100:.2f}%")

    for pred in y_pred:
        print(pred)

if __name__ == "__main__":
    main()
