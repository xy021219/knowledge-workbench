SELECT 'CREATE DATABASE rag_test'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'rag_test')\gexec
