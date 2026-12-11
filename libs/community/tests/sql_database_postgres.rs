//! `SQLDatabase` on the PostgreSQL database named by
//! `LANGCHAIN_TEST_POSTGRES_URL`. Skipped when unset.

#![cfg(feature = "sql-database-postgres")]
#![allow(clippy::unwrap_used)]

use langchain_community::utilities::sql_database::{ConnectOptions, connect_pool};
use langchain_community::utilities::{SQLDatabase, SQLDatabaseOptions};

const URL_VAR: &str = "LANGCHAIN_TEST_POSTGRES_URL";

#[tokio::test]
async fn describes_and_queries_a_schema() {
    let Ok(url) = std::env::var(URL_VAR) else {
        eprintln!("skipped: set {URL_VAR} to run the PostgreSQL SQLDatabase test");
        return;
    };
    let pool = connect_pool(&url, &ConnectOptions::default()).await.unwrap();
    let schema = format!("lc_sql_{}", std::process::id());
    let client = pool.get().await.unwrap();
    client
        .batch_execute(&format!(
            "DROP SCHEMA IF EXISTS {schema} CASCADE; CREATE SCHEMA {schema};
             CREATE TABLE {schema}.items (id serial PRIMARY KEY, name varchar(20) NOT NULL,
               price numeric(10,2), made timestamp, ok boolean DEFAULT true);
             INSERT INTO {schema}.items (name, price, made, ok)
               VALUES ('pen', 1.50, '2020-01-02 03:04:00', true);"
        ))
        .await
        .unwrap();
    drop(client);
    let options = SQLDatabaseOptions { schema: Some(schema.clone()), ..Default::default() };
    let db = SQLDatabase::from_postgres_pool(pool.clone(), options).await.unwrap();
    assert_eq!(db.dialect(), "postgresql");
    assert_eq!(db.get_usable_table_names(), ["items"]);
    let info = db.get_table_info(None).await.unwrap();
    assert_eq!(
        info,
        format!(
            "\nCREATE TABLE {schema}.items (\n\tid SERIAL NOT NULL, \n\tname VARCHAR(20) NOT \
             NULL, \n\tprice NUMERIC(10, 2), \n\tmade TIMESTAMP WITHOUT TIME ZONE, \n\tok \
             BOOLEAN DEFAULT true, \n\tCONSTRAINT items_pkey PRIMARY KEY (id)\n)\n\n/*\n3 rows \
             from items table:\nid\tname\tprice\tmade\tok\n1\tpen\t1.50\t2020-01-02 \
             03:04:00\tTrue\n*/"
        )
    );
    assert_eq!(
        db.run_no_throw("SELECT name, price, made, ok FROM items").await.unwrap(),
        "[('pen', Decimal('1.50'), datetime.datetime(2020, 1, 2, 3, 4), True)]"
    );
    let error = db.run_no_throw("SELECT * FROM nope").await.unwrap();
    assert_eq!(
        error,
        "Error: (psycopg2.errors.UndefinedTable) relation \"nope\" does not exist\nLINE 1: \
         SELECT * FROM nope\n                      ^\n\n[SQL: SELECT * FROM nope]\n(Background \
         on this error at: https://sqlalche.me/e/20/f405)"
    );
    pool.get()
        .await
        .unwrap()
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
}

#[tokio::test]
async fn describes_identity_columns_and_reads_arrays_bytea_and_timestamptz() {
    let Ok(url) = std::env::var(URL_VAR) else {
        eprintln!("skipped: set {URL_VAR} to run the PostgreSQL SQLDatabase test");
        return;
    };
    let pool = connect_pool(&url, &ConnectOptions::default()).await.unwrap();
    let schema = format!("lc_sql_x_{}", std::process::id());
    pool.get()
        .await
        .unwrap()
        .batch_execute(&format!(
            "SET TIME ZONE 'UTC'; DROP SCHEMA IF EXISTS {schema} CASCADE; CREATE SCHEMA {schema};
             CREATE TABLE {schema}.extras (id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
               tags text[], blob bytea, at timestamptz,
               twice integer GENERATED ALWAYS AS (id * 2) STORED);
             INSERT INTO {schema}.extras (tags, blob, at)
               VALUES ('{{a,\"b c\"}}', '\\x00ff', '2024-05-06 07:08:09+00');"
        ))
        .await
        .unwrap();
    let options = SQLDatabaseOptions {
        schema: Some(schema.clone()),
        sample_rows_in_table_info: 0,
        ..Default::default()
    };
    let db = SQLDatabase::from_postgres_pool(pool.clone(), options).await.unwrap();
    let info = db.get_table_info(None).await.unwrap();
    assert_eq!(
        info,
        format!(
            "\nCREATE TABLE {schema}.extras (\n\tid INTEGER GENERATED ALWAYS AS IDENTITY \
             (INCREMENT BY 1 START WITH 1 MINVALUE 1 MAXVALUE 2147483647 CACHE 1 NO CYCLE), \
             \n\ttags TEXT[], \n\tblob BYTEA, \n\tat TIMESTAMP WITH TIME ZONE, \n\ttwice \
             INTEGER GENERATED ALWAYS AS ((id * 2)) STORED, \n\tCONSTRAINT extras_pkey \
             PRIMARY KEY (id)\n)"
        )
    );
    // The session time zone is the server's, so only the shape is fixed.
    let rows = db.run_no_throw("SELECT tags, at FROM extras").await.unwrap();
    assert!(rows.starts_with("[(['a', 'b c'], datetime.datetime(2024, 5, 6, "), "{rows}");
    assert!(rows.contains("tzinfo=datetime.timezone"), "{rows}");
    let blob = db.run_no_throw("SELECT blob FROM extras").await.unwrap();
    assert!(blob.starts_with("[(<memory at 0x"), "{blob}");
    pool.get()
        .await
        .unwrap()
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
}
