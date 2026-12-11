# ============================================================
# Part 2 of 6 - EDA: churn by contract and by customer categories
# Owner: 3wad
# Run order: needs part 1 to run first.
# ============================================================

# %%
# Compare churn across contract types
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x='Contract', hue='Churn', palette='Set2')
plt.title('Churn by Contract Type')
plt.xlabel('Contract')
plt.ylabel('Number of Customers')
plt.xticks(rotation=15)
plt.show()

# %%
# Compare churn rates across important customer categories
category_features = [
    'Contract',
    'InternetService',
    'PaymentMethod',
    'TechSupport'
]

df_plot = df.copy()
df_plot['ChurnFlag'] = (df_plot['Churn'] == 'Yes').astype(int)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

for feature, axis in zip(category_features, axes.flat):
    churn_rate = (
        df_plot.groupby(feature, observed=False)['ChurnFlag']
        .mean()
        .sort_values(ascending=False)
    )

    sns.barplot(
        x=churn_rate.index,
        y=churn_rate.values,
        color='steelblue',
        ax=axis
    )

    axis.set_title(f'Churn Rate by {feature}')
    axis.set_xlabel(feature)
    axis.set_ylabel('Churn Rate')
    axis.set_ylim(0, 1)
    axis.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f'{value:.0%}')
    )
    axis.tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.show()
