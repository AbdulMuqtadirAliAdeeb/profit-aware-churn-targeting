"""Run the whole project: python run_pipeline.py"""
import matplotlib

matplotlib.use("Agg")

from src import data, evaluate, explain, fairness, outreach, plots, profit


def main():
    df = data.load_clean()
    plots.churn_rates(df)
    plots.numeric_distributions(df)
    X_train, X_test, y_train, y_test = data.split(df)

    results = evaluate.train_all(X_train, y_train)
    selected = evaluate.select(results)
    table = evaluate.evaluate_all(results, X_test, y_test)
    evaluate.save_results(results, table, selected)
    evaluate.plot_auc(table, selected)
    evaluate.plot_selected(results, selected, y_test)
    print(f"\nSelected: {selected}\n{table.round(3).to_string()}")

    chosen = results[selected]
    if selected != "Neural Network (MLP)":
        values, features = explain.shap_values(chosen["pipeline"], X_train, X_test)
        explain.plot_summary(values, features, selected)

    pred = (chosen["test_prob"] >= chosen["threshold"]).astype(int)
    groups = fairness.by_group(X_test, y_test, pred)
    metrics = fairness.metrics(X_test, y_test, pred)
    fairness.save(groups, metrics)
    print(f"\n{groups.round(3).to_string(index=False)}\n\n{metrics.round(3).to_string()}")

    a = profit.Assumptions()
    prob = chosen["test_prob"]
    threshold = profit.best_profit_threshold(
        y_train, chosen["oof_prob"], X_train["MonthlyCharges"], a
    )
    contacts = profit.policies(X_test, prob, chosen["threshold"], threshold, a)
    comparison = profit.compare(X_test, y_test, contacts, a)
    grid = profit.sensitivity(X_test, y_test, prob)
    calibration_table, stats = profit.calibration(y_test, prob)
    contacted = contacts[profit.MAIN].astype(int)
    profit.save(
        comparison, grid, calibration_table, fairness.by_group(X_test, y_test, contacted)
    )
    profit.plot_calibration(calibration_table, stats)
    profit.plot_policies(comparison)
    profit.plot_sensitivity(grid)
    print(f"\n{comparison.round(2).to_string()}")

    lists = outreach.assign(prob, X_test["MonthlyCharges"], a)
    list_table = outreach.summary(X_test, y_test, lists, a)
    costs = outreach.break_even_cost(X_test, y_test, lists, a)
    missed = outreach.missed_churners(X_test, y_test, lists)
    outreach.save(list_table, costs, missed)
    outreach.plot_missed(missed)
    print(f"\n{list_table.round(3).to_string()}\n\n{missed.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
